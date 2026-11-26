"""Lua scripts that must run atomically inside Redis.

Three operations cannot be expressed as plain command pipelines without a
read-modify-write race: plan convergence, lock release, and lock renewal.
Redis executes a script as one unit, so the check and the mutation cannot be
interleaved by another client.
"""

from __future__ import annotations

# KEYS[1] = plan_state hash
# ARGV[1] = task_id, ARGV[2] = status ("COMPLETED"), ARGV[3] = total_required
#
# Why the extra __finalized__ field: returning 1 whenever "completed >= required"
# lets every caller that arrives after the threshold also trigger the next step.
# HSETNX gives the token of ownership to exactly one caller.
PLAN_STATE_COMPLETE = """
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
local required = tonumber(ARGV[3])
local completed = 0
for _, value in ipairs(redis.call('HVALS', KEYS[1])) do
    if value == 'COMPLETED' then
        completed = completed + 1
    end
end
if completed < required then
    return 0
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
