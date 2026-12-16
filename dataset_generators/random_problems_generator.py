import numpy as np

from lib.distribution import DiscreteDistribution
from lib.graph import PrecedenceGraph
from lib.job import Job
from lib.problem import Problem


def generate_random_problems(problems_num, jobs_num, workers_num,
                             save_dir='../data/problems/',
                             start_n_nodes_range=(1, 3),
                             end_n_nodes_range=(1, 3),
                             init_dur_range=(5, 10),
                             delta_dur_range=(1, 4),
                             seed=0, indent=None):
    topology_seeds, duration_seeds = np.random.SeedSequence(seed).spawn(2)
    topology_rng = np.random.default_rng(topology_seeds)
    duration_rng = np.random.default_rng(duration_seeds)
    for index in range(problems_num):
        g = PrecedenceGraph()
        g.random_network(number_of_nodes=jobs_num,
                         start_n_node_range=start_n_nodes_range,
                         end_n_node_range=end_n_nodes_range,
                         seed=int(topology_rng.integers(0, 2**63)))
        print(f'GRAPH:\n{g}\n ===================')
        init_durations = duration_rng.integers(*init_dur_range, size=jobs_num)
        print(f'INIT DURATIONS: {init_durations}')

        delta_durations = duration_rng.integers(*delta_dur_range, size=jobs_num)
        print(f'DELTA DURATIONS: {delta_durations}')
        duration_ranges = zip(init_durations - delta_durations, init_durations + delta_durations)
        dur_distributions = [DiscreteDistribution.set_uniform(a, b) for a, b in duration_ranges]
        jobs = [Job(job_id=i, init_duration=int(init_durations[i]), dur_dist=d) for i, d in enumerate(dur_distributions)]

        p = Problem(graph=g, jobs=jobs, n_workers=workers_num, n_jobs=len(jobs))
        file_name = f'rand_p_{jobs_num}_j_{workers_num}_w_discrD_{init_dur_range[0]}_{init_dur_range[1]}_{delta_dur_range[0]}_{delta_dur_range[1]}-{index}.json'
        p.save_to_file(save_dir + file_name, indent=indent)

def generate_toy_problem(jobs_num: int, workers_num: int) -> None:
    generate_random_problems(problems_num=1,
                             jobs_num=jobs_num,
                             workers_num=workers_num,
                             save_dir='../data/toy_problems/',
                             start_n_nodes_range=(1, 3),
                             end_n_nodes_range=(1, 3),
                             init_dur_range=(3, 4),
                             delta_dur_range=(0, 2),
                             seed=0, indent=4)


def main():
    save_dir = '../data/problems/'
    problems_num = 30
    start_n_nodes_range = (1, 3)
    init_dur_range = (5, 10)
    delta_dur_range = (1, 4)

    jobs_nums = [30, 60, 90]
    workers_nums = [4, 6, 7]

    for jobs_num, workers_num in zip(jobs_nums, workers_nums):
        generate_random_problems(problems_num=problems_num,
                                 jobs_num=jobs_num,
                                 workers_num=workers_num,
                                 save_dir=save_dir,
                                 start_n_nodes_range=start_n_nodes_range,
                                 init_dur_range=init_dur_range,
                                 delta_dur_range=delta_dur_range)


if __name__ == '__main__':
    # main()
    generate_toy_problem(jobs_num=7, workers_num=2)
