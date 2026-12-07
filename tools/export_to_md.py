"""Convert a Kiro 'Export Chat' folder (messages.jsonl + session.json) into one readable Markdown transcript.

Usage:  python tools/export_to_md.py <messages.jsonl> <session.json> <out.md>
Example: python tools/export_to_md.py ~/Downloads/messages.jsonl ~/Downloads/session.json transcripts/01_eda-analyst_cycle0.md

Only formatting is done here: nothing is added, summarized or removed except hidden reasoning signatures.
"""
import json, sys

msgs_path, sess_path, out_path = sys.argv[1:4]
sess = json.load(open(sess_path))
rows = [json.loads(l) for l in open(msgs_path) if l.strip()]

out = []
out.append(f"# Transcript: {sess.get('title','(untitled)')}\n")
out.append(f"- Agent: **{sess.get('agentMode')}**")
disp = sess.get("contextSnapshotModelDisplay", {}).get("display") or sess.get("modelId")
out.append(f"- Model setting: **{disp}** (modelId={sess.get('modelId')})")
out.append(f"- Autopilot: {sess.get('autopilot')}")
out.append(f"- Created: {sess.get('createdAt')}   Last modified: {sess.get('lastModifiedAt')}\n")

credits = None
for r in rows:
    p = r["payload"]; t = p.get("type"); ts = r.get("timestamp", "")
    if t == "user":
        out.append(f"\n---\n## USER  ({ts})\n\n{p.get('content','')}\n")
    elif t == "assistant":
        if p.get("operationType") == "Reasoning":
            continue
        txt = (p.get("content") or "").strip()
        if txt and txt != "...":
            out.append(f"\n**ASSISTANT** ({ts}):\n\n{txt}\n")
    elif t == "tool_call":
        a = p.get("args", {})
        if p.get("toolName") == "execute_bash":
            out.append(f"\n> **Tool: shell** {a.get('description','')}\n> ```\n> {a.get('command','')}\n> ```\n")
        elif p.get("toolName") in ("fs_write", "str_replace"):
            out.append(f"\n> **Tool: {p['toolName']}** `{a.get('path','')}`\n")
        else:
            out.append(f"\n> **Tool: {p.get('toolName')}** `{json.dumps(a)[:200]}`\n")
    elif t == "tool_result":
        c = str(p.get("content", ""))
        if len(c) > 1500:
            c = c[:1500] + "\n... [truncated in this view; full text is in messages.jsonl]"
        out.append(f"\n> Result (success={p.get('success')}):\n> ```\n" + "\n".join("> " + l for l in c.splitlines()) + "\n> ```\n")
    elif t == "interaction_resolved":
        out.append(f"\n> _Human approval: {p.get('selectedOption')}_\n")
    elif t == "usage_summary":
        s = p.get("promptTurnSummaries", [{}])[0]
        credits = (s.get("usage"), p.get("elapsedTime"))

if credits:
    out.append(f"\n---\n**Usage:** {credits[0]:.2f} credits, elapsed {credits[1]/60000:.1f} min\n")
open(out_path, "w").write("\n".join(out))
print("wrote", out_path)
