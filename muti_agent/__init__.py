"""Minimal package root for the standalone blackboard export.

The blackboard modules use absolute imports (``muti_agent.blackboard...``) so the
same files can be dropped into a larger agent project later. This file keeps the
namespace importable without pulling in the rest of the reference implementation.
"""
