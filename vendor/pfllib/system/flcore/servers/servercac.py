# Modified from PFLlib for the wearable IoT study. See THIRD_PARTY.md.
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import time
import torch
import copy
from flcore.clients.clientcac import clientCAC
from flcore.servers.serverbase import Server

class FedCAC(Server):

    def __init__(self, args, times):
        super().__init__(args, times)
        args.beta = int(args.beta)
        self.set_slow_clients()
        self.set_clients(clientCAC)
        print(f'\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}')
        print('Finished creating server and clients.')
        self.Budget = []
        self.epoch = -1

    def train(self):
        for i in range(self.global_rounds + 1):
            self.epoch = i
            s_t = time.time()
            self.selected_clients = self.select_clients()
            if i == 0:
                self.send_models()
            if i % self.eval_gap == 0:
                print(f'\n-------------Round number: {i}-------------')
                print('\nEvaluate personalized models')
                self.evaluate()
            for client in self.selected_clients:
                client.train()
            self.receive_models()
            self.aggregate_parameters()
            self.send_models()
            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])
            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break
        print('\nBest accuracy.')
        print(max(self.rs_test_acc))
        print('\nAverage time cost per round.')
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        self.save_results()
        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientCAC)
            print(f'\n-------------Fine tuning round-------------')
            print('\nEvaluate new clients')
            self.evaluate()

    def get_customized_global_models(self):
        assert type(self.args.beta) == int and self.args.beta >= 1
        num_clients = len(self.selected_clients)
        overlap_buffer = [[] for i in range(num_clients)]
        for i in range(num_clients):
            for j in range(num_clients):
                if i == j:
                    continue
                overlap_rate = 1 - torch.sum(torch.abs(self.selected_clients[i].critical_parameter.to(self.device) - self.selected_clients[j].critical_parameter.to(self.args.device))) / float(torch.sum(self.selected_clients[i].critical_parameter.to(self.args.device)).cpu() * 2)
                overlap_buffer[i].append(overlap_rate)
        overlap_buffer_tensor = torch.tensor(overlap_buffer)
        overlap_sum = overlap_buffer_tensor.sum()
        overlap_avg = overlap_sum / ((num_clients - 1) * num_clients)
        overlap_max = overlap_buffer_tensor.max()
        threshold = overlap_avg + (self.epoch + 1) / self.args.beta * (overlap_max - overlap_avg)
        for i in range(num_clients):
            w_customized_global = copy.deepcopy(self.selected_clients[i].model.state_dict())
            collaboration_clients = [i]
            index = 0
            for j in range(num_clients):
                if i == j:
                    continue
                if overlap_buffer[i][index] >= threshold:
                    collaboration_clients.append(j)
                index += 1
            for key in w_customized_global.keys():
                for client in collaboration_clients:
                    if client == i:
                        continue
                    w_customized_global[key] += self.selected_clients[client].model.state_dict()[key]
                w_customized_global[key] = torch.div(w_customized_global[key], float(len(collaboration_clients)))
            self.selected_clients[i].customized_model.load_state_dict(w_customized_global)

    def send_models(self):
        if self.epoch != 0:
            self.get_customized_global_models()
        super().send_models()
