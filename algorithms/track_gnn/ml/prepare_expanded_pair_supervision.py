"""P54-AD interface preparation only; no --train or --run interface."""
import argparse
import json
import expanded_pair_supervision as x
if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare-only',action='store_true');g.add_argument('--verify-only',metavar='DIRECTORY');a=parser.parse_args()
    print(json.dumps(x.prepare(a.verify_only),ensure_ascii=False,allow_nan=False))
