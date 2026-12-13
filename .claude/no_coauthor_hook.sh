#!/bin/sh
# PreToolUse(Bash): deny git commits whose command line carries a Co-Authored-By trailer.
cmd=$(jq -r '.tool_input.command // empty')
if printf '%s' "$cmd" | grep -Eq 'git[[:space:]].*commit' && printf '%s' "$cmd" | grep -Eqi 'co-authored-by'; then
  jq -n '{hookSpecificOutput:{hookEventName:"PreToolUse",permissionDecision:"deny",permissionDecisionReason:"This repo forbids Co-Authored-By trailers in commit messages. Remove the trailer and commit again."}}'
fi
exit 0
