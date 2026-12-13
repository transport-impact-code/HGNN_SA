"""Run a tiny synthetic integration test without touching research artifacts."""
from pathlib import Path
import shutil
import sys
import tempfile


def main():
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "src_all"
        shutil.copytree(Path(__file__).resolve().parent / "src_all", src)
        sys.path.insert(0, str(src))
        import torch
        import config
        import route_dataset
        import train_hgnn
        import sa
        import hgnn_sa
        import random_topk_sa
        from cvrp import generate_initial_solution, is_solution_feasible

        torch.set_num_threads(2)
        sa.set_seed(42)
        dataset = route_dataset.generate_route_dataset(
            20, num_instances=10, routes_per_instance=20, verbose=False
        )
        route_dataset.save_route_dataset(dataset, config.dataset_path(20))
        train_hgnn.NUM_EPOCHS = 1
        train_hgnn.train_problem_size(20)
        device = torch.device("cpu")
        model = hgnn_sa.load_hgnn_model(20, device)
        instance, matrix = sa.reconstruct_instance(101, 20)
        initial = generate_initial_solution(instance)
        for solver, options in [
            (sa.run_full_sa, {}),
            (random_topk_sa.run_random_topk_sa, dict(top_k=3)),
            (hgnn_sa.run_hgnn_sa, dict(model=model, device=device, top_k=3)),
        ]:
            result = solver(instance, matrix, initial, num_candidates=12,
                            iterations=4, **options)
            if not is_solution_feasible(result["best_solution"], instance):
                raise RuntimeError(solver.__name__ + " returned an infeasible solution")
            print(solver.__name__, result["best_cost"])
        print("Smoke test passed")


if __name__ == "__main__":
    main()
