"""P54-Y freeze/run/reproduce read-only TRAIN supervision diagnostics."""
import argparse
import json
import physical_supervision_audit as experiment

if __name__=='__main__':
    p=argparse.ArgumentParser();a=p.add_mutually_exclusive_group(required=True)
    a.add_argument('--prepare-only',action='store_true');a.add_argument('--run',metavar='DIRECTORY');a.add_argument('--verify-only',metavar='DIRECTORY')
    v=p.parse_args();result=experiment.prepare() if v.prepare_only else experiment.run(v.run or v.verify_only,bool(v.verify_only))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
