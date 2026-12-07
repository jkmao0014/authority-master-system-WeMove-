"""P54-AC planning/reproduction only: there is deliberately no execute/train command."""
import argparse
import json
import hard_ranking_coverage_plan as plan

if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--verify-only',metavar='DIRECTORY');args=parser.parse_args()
    print(json.dumps(plan.prepare(args.verify_only),ensure_ascii=False,allow_nan=False))
