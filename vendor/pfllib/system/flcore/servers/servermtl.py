# Modified from PFLlib for the wearable IoT study. See THIRD_PARTY.md.
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import time
import torch
from flcore.clients.clientmtl import clientMTL
from flcore.servers.serverbase import Server
from threading import Thread

class FedMTL(Server):

    def __init__(self, args, times):
        super().__init__(args, times)
        self.dim = len(self.flatten(self.global_model))
        self.W_glob = torch.zeros((self.dim, self.num_join_clients), device=args.device)
        self.device = args.device
        I = torch.ones((self.num_join_clients, self.num_join_clients))
        i = torch.ones((self.num_join_clients, 1))
        omega = (I - 1 / self.num_join_clients * i.mm(i.T)) ** 2
        self.omega = omega.to(args.device)
        self.set_slow_clients()
        self.set_clients(clientMTL)
        print(f'\nJoin clients / total clients: {self.num_join_clients} / {self.num_clients}')
        print('Finished creating server and clients.')
        self.Budget = []

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.aggregate_parameters()
            if i % self.eval_gap == 0:
                print(f'\n-------------Round number: {i}-------------')
                print('\nEvaluate personalized models')
                self.evaluate()
            for idx, client in enumerate(self.selected_clients):
                start_time = time.time()
                client.set_parameters(self.W_glob, self.omega, idx)
                client.send_time_cost['num_rounds'] += 1
                client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)
                client.train()
            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])
            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break
        print('\nBest accuracy.')
        print(max(self.rs_test_acc))
        print('\nAverage time cost per round.')
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        self.save_results()

    def flatten(self, model):
        state_dict = model.state_dict()
        keys = state_dict.keys()
        W = [state_dict[key].flatten() for key in keys]
        return torch.cat(W)

    def aggregate_parameters(self):
        self.W_glob = torch.zeros((self.dim, self.num_join_clients), device=self.device)
        for idx, client in enumerate(self.selected_clients):
            self.W_glob[:, idx] = self.flatten(client.model)
