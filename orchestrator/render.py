"""Render a kernel script.py from script_tpl.py (runs on the VPS).
Args: ONLY_RE STORE SKIP_RE SLUG WORK
Replaces placeholders, embedding repo.tgz and previous results as base64 —
large payloads go through files, not shell arguments (ARG_MAX killed sed).
"""
import base64, os, sys


def main():
    only_re, store, skip_re, slug, work = sys.argv[1:6]
    tpl_path = os.path.expanduser("~/kaggle-orchestrator/script_tpl.py")
    tpl = open(tpl_path).read()

    b64 = ""
    tgz = os.path.join(work, "repo-for-embed.tgz")
    if os.path.exists(tgz):
        b64 = base64.b64encode(open(tgz, "rb").read()).decode()

    rb64 = ""
    res = os.path.expanduser(f"~/DL-IITB-SEM2/core/results/results-{slug}.csv")
    if os.path.exists(res):
        rb64 = base64.b64encode(open(res, "rb").read()).decode()

    out = (tpl.replace("{{ONLY_RE}}", only_re)
              .replace("{{STORE}}", store)
              .replace("{{SKIP_RE}}", skip_re)
              .replace("{{REPO_B64}}", b64)
              .replace("{{RESULTS_B64}}", rb64))
    dest = os.path.join(work, "pkg", "script.py")
    open(dest, "w").write(out)
    print(f"rendered {dest}: {len(out)} bytes "
          f"(repo {len(b64)//1024}KB, results {len(rb64)//1024}KB)")


if __name__ == "__main__":
    main()
