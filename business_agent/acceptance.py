"""Execute stages in order. Preserve logs and stop on the first nonzero exit."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from .store import OUT, PDF

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,TEMP=str(OUT),TMP=str(OUT))
    reference=OUT/"pdf.csv"
    def check_inputs():
        cases=json.loads((PDF.parent/"cases.json").read_text(encoding="utf8"))
        if len(cases)!=144 or len({r["project"] for r in cases})!=24 or len(list(PDF.glob("*.pdf")))!=72:
            raise SystemExit("Wrong dataset")
        if reference.exists():
            with reference.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if hashlib.sha256(Path(row["Path"]).read_bytes()).hexdigest()!=row["Hash"].lower():
                        raise SystemExit("Source changed: "+row["Path"])
    check_inputs()
    stages=[["unittest","tests.test_paper_harness","tests.test_paper_research_reports","tests.test_paper_qdrant"]]
    stages.extend([["unittest","business_agent.test_"+suffix] for suffix in ("store","gateway","rules","engine","web")])
    stages[-1].extend(["business_agent.test_agent_loop","business_agent.test_public"])
    stages.append(["business_agent.evaluate"])
    stages.append(["unittest","tests.test_paper_harness","tests.test_paper_qdrant","tests.test_paper_research.PlanAndStateTests",
                   "tests.test_paper_research_reports","tests.test_paper_comparison"])
    for i,args in enumerate(stages):
        p=subprocess.run([sys.executable,"-X","utf8","-m",*args],env=env,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (OUT/f"stage-{i}.log").write_bytes(p.stdout)
        print(i,args[0],p.stdout.decode("utf8","replace")[-1400:],flush=True)
        if p.returncode:
            raise SystemExit(p.returncode)
    check_inputs()
    print("PASS: offline acceptance. Browser TCP, live Ollama and live Qdrant not tested.")
    if "--tcp" in sys.argv:
        subprocess.run([sys.executable,"-X","utf8","-m","unittest","-v",
                        "tests.test_paper_research.TransportAndApiTests","business_agent.tcp_check"],
                        env=env,check=True,timeout=45)

if __name__=="__main__":
    main()
