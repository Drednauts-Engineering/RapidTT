"""Make the weights that the active profiles name from the official release: one part, for the host of one rank.

  official   what the engine reads of the release itself, without the routed experts (config/official.json)
  dense      the matrices of the model beside the experts, where the precision profile takes them from a converted set
  draft      the same for the draft model, with its experts
  experts    the routed experts, on a card of the host

It makes the files that are missing and says before how much that is. Nothing is replaced or deleted, and a file gets its
name when it is complete: started again, the program goes on. The release is read where the machine profile says. A host
that does not have it asks for it through the standard streams (release.py).
"""
import argparse
import os


def layers(text):
    ends = [part.partition('-') for part in text.split(',')]
    return [l for a, _, b in ends for l in range(int(a), int(b or a)+1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('part', choices=('official', 'dense', 'draft', 'experts'))
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--layers', type=layers, help='of dense and experts, for example 0-3,39 (default: all)')
    p.add_argument('--plan', action='store_true', help='only say what would be written')
    p.add_argument('--check', action='store_true', help='write nothing: make everything again and compare')
    args = p.parse_args()
    # The last bits of a product depend on the number of threads and on the code that OpenBLAS picks for the CPU. The parts
    # set the number (ldlq.threads). Those that need no card take the plainest code, which every CPU has: so they come out
    # the same everywhere, and the sets of 1214 were made with it.
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    if args.part != 'experts':
        os.environ['OPENBLAS_CORETYPE'] = 'Prescott'
    from . import make
    make.run(**vars(args))


if __name__ == '__main__':
    main()
