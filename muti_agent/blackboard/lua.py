"""Lua scripts that must run atomically inside Redis.

Every operation here is a check-then-act or allocate-then-publish sequence.
Split across round trips, another client can observe or act on the gap; inside
one script Redis runs the whole sequence as a single unit.
"""

from __future__ import annotations

# The writer serializes metadata with this exact prefix; the script splices the
# allocated version in, so stored metadata stays self-describing.
META_VERSION_PLACEHOLDER = b'{"version":0,'

# KEYS[1] = seq, KEYS[2] = data, KEYS[3] = rank, KEYS[4] = index
# ARGV[1] = payload blob, ARGV[2] = metadata (with placeholder version),
# ARGV[3] = ttl seconds, ARGV[4] = slot member, ARGV[5] = updated_at,
# ARGV[6] = score or ''
#
# INCR and HSET in one unit: a reader that sees seq == N is guaranteed that vN
# exists. As two round trips, an unpinned read between them hit a missing vN.
BB_WRITE = """
local v = redis.call('INCR', KEYS[1])
local meta = '{"version":' .. v .. string.sub(ARGV[2], 13)
redis.call('HSET', KEYS[2], 'v' .. v, ARGV[1], 'm' .. v, meta)
if ARGV[6] ~= '' then
    redis.call('ZADD', KEYS[3], ARGV[6], string.format('v%010d', v))
end
redis.call('ZADD', KEYS[4], ARGV[5], ARGV[4])
local ttl = tonumber(ARGV[3])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
redis.call('EXPIRE', KEYS[3], ttl)
if redis.call('TTL', KEYS[4]) < ttl then
    redis.call('EXPIRE', KEYS[4], ttl)
end
return v
"""

# KEYS[1] = data, KEYS[2] = rank
# ARGV[1] = payload field (vN), ARGV[2] = rank member, ARGV[3] = score
#
# Refuses to rank a version that does not exist, and lets the rank inherit the
# payload's remaining TTL so a score never outlives what it points at.
BB_SET_SCORE = """
if redis.call('HEXISTS', KEYS[1], ARGV[1]) == 0 then
    return 0
end
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[2])
local pttl = redis.call('PTTL', KEYS[1])
if pttl > 0 then
    redis.call('PEXPIRE', KEYS[2], pttl)
end
return 1
"""

# KEYS[1] = seq, KEYS[2] = data, KEYS[3] = rank, KEYS[4] = index
# ARGV[1] = version, ARGV[2] = payload blob, ARGV[3] = metadata,
# ARGV[4] = ttl seconds, ARGV[5] = slot member, ARGV[6] = updated_at,
# ARGV[7] = score or ''
#
# Replays an archived version under its original number, so handles already
# quoted in the conversation keep pointing at the same bytes after resume.
BB_RESTORE = """
local field = 'v' .. ARGV[1]
if redis.call('HEXISTS', KEYS[2], field) == 1 then
    return 0
end
local version = tonumber(ARGV[1])
redis.call('HSET', KEYS[2], field, ARGV[2], 'm' .. ARGV[1], ARGV[3])
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if version > current then
    redis.call('SET', KEYS[1], ARGV[1])
end
if ARGV[7] ~= '' then
    redis.call('ZADD', KEYS[3], ARGV[7], string.format('v%010d', version))
end
local seen = redis.call('ZSCORE', KEYS[4], ARGV[5])
if not seen or tonumber(seen) < tonumber(ARGV[6]) then
    redis.call('ZADD', KEYS[4], ARGV[6], ARGV[5])
end
local ttl = tonumber(ARGV[4])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
redis.call('EXPIRE', KEYS[3], ttl)
if redis.call('TTL', KEYS[4]) < ttl then
    redis.call('EXPIRE', KEYS[4], ttl)
end
return 1
"""

# KEYS[1] = plan_state hash
# ARGV[1] = task_id, ARGV[2] = ttl seconds, ARGV[3..] = required task ids
#
# Convergence checks membership, not a count: counting COMPLETED values lets a
# duplicate or unplanned task id stand in for a required one that never ran.
# HSETNX on __finalized__ hands the right to advance to exactly one caller.
PLAN_STATE_COMPLETE = """
redis.call('HSET', KEYS[1], ARGV[1], 'COMPLETED')
redis.call('EXPIRE', KEYS[1], ARGV[2])
for i = 3, #ARGV do
    if redis.call('HGET', KEYS[1], ARGV[i]) ~= 'COMPLETED' then
        return 0
    end
end
if redis.call('HSETNX', KEYS[1], '__finalized__', '1') == 1 then
    return 1
end
return 0
"""

# KEYS[1] = lock key, ARGV[1] = owner token
# Compare-then-delete prevents a slow holder from deleting a successor's lock.
LOCK_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

# KEYS[1] = lock key, ARGV[1] = owner token, ARGV[2] = ttl in milliseconds
LOCK_RENEW = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""
