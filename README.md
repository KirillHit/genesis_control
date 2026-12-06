# genesis_control
GPU-accelerated reinforcement learning environments for control and robotics, featuring classic benchmarks and custom tasks built on Genesis World

## Simulation device and performance

Optionally, choose `gs.gpu` or `gs.cpu` before creating an environment. Performance mode can speed up long runs that reuse the same model and number of environments.

```python
import genesis as gs

gs.init(backend=gs.gpu, performance_mode=True, use_deterministic_algorithms=True)
```

In performance mode, GPU buffers persist after `env.close()`. Call `gs.destroy()`
when done with all scenes, then `gs.init()` before the next independent run.
