"""Predict each client with its round-480 FedBN model."""
import sys
import mv_common as M
import lg_worker as worker

worker.STORE = M.STORE / 'bn'

if __name__ == '__main__':
    sys.exit(worker.main())
