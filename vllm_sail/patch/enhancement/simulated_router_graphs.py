# SPDX-License-Identifier: Apache-2.0

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch
from vllm_sail.registry.simulated_router import (
    initialize_worker_routing,
    uniform_simulation_enabled,
)


def install():
    if not uniform_simulation_enabled():
        return

    from vllm.compilation import breakable_cudagraph, cuda_graph
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_sail.patch._upstream import simulated_router_graphs as bodies

    remove_when = "Upstream exposes a pre-capture graph RNG registration callback."
    patch(
        "vllm.compilation.cuda_graph",
        "CUDAGraphWrapper.__call__",
        reason="Register the independent simulation RNG before wrapper capture.",
        remove_when=remove_when,
    )(bind_body(bodies.__call__, cuda_graph))
    patch(
        "vllm.compilation.breakable_cudagraph",
        "BreakableCUDAGraphCapture._begin_segment",
        reason="Register the independent simulation RNG on each new graph segment.",
        remove_when=remove_when,
    )(bind_body(bodies._begin_segment, breakable_cudagraph))

    original_init_device = Worker.init_device

    @patch(
        "vllm.v1.worker.gpu_worker",
        "Worker.init_device",
        reason="Bind the simulation RNG before profiling, independently of sampling reseeds.",
        remove_when="Upstream exposes a worker-scoped simulation RNG seeded from model configuration.",
    )
    def init_device(self):
        result = original_init_device(self)
        initialize_worker_routing(self.vllm_config, self.device)
        return result
