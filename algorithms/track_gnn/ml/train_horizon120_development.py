"""Freeze first; train six bounded jobs or verify completed checkpoints without fitting."""
import argparse
from horizon120_development import prepare, train, text

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-only',action='store_true')
    action.add_argument('--train',metavar='DIRECTORY')
    action.add_argument('--verify-only',metavar='DIRECTORY')
    args=parser.parse_args()
    result=prepare() if args.prepare_only else train(args.train or args.verify_only,verify_only=bool(args.verify_only))
    print(text(result),end='')
