"""Opt-in instrumented vLLM worker; never used by formal configurations."""

import os

from vllm.v1.worker.gpu_worker import Worker

from sllm.backends.startup_probe_trace import StartupTrace


class InstrumentedWorker(Worker):
    def __init__(self, *args, **kwargs):
        output = os.environ["SLLM_EP4_PROBE_DIR"]
        interval = float(os.environ["SLLM_EP4_PROBE_STACK_INTERVAL_S"])
        self._startup_trace = StartupTrace(
            output, "worker", metadata=self._startup_probe_metadata,
            stack_interval=interval,
        )
        with self._startup_trace.step("worker.__init__"):
            super().__init__(*args, **kwargs)

    def _startup_probe_metadata(self):
        parallel = getattr(self, "parallel_config", None)
        return {
            "dp_rank": getattr(parallel, "data_parallel_rank", None),
            "dp_size": getattr(parallel, "data_parallel_size", None),
        }

    def init_device(self, *args, **kwargs):
        with self._startup_trace.step("worker.init_device"):
            result = super().init_device(*args, **kwargs)
            for name in (
                "profile_run", "load_model", "initialize_kv_cache", "_dummy_run",
                "_dummy_sampler_run", "_dummy_pooler_run", "capture_model",
            ):
                if hasattr(self.model_runner, name):
                    self._startup_trace.wrap(self.model_runner, name, "runner." + name)
            # Instrument this dedicated worker process only; no package file is edited.
            from vllm.v1.worker import gpu_worker
            self._startup_trace.wrap(gpu_worker, "kernel_warmup", "worker.kernel_warmup")
            return result

    def load_model(self, *args, **kwargs):
        with self._startup_trace.step("worker.load_model"):
            result = super().load_model(*args, **kwargs)
        timeout = float(os.environ.get("SLLM_EP4_LOAD_GATE_TIMEOUT_S", "0"))
        if timeout != 0:
            from sllm.backends.ep4_load_gate import wait_after_load
            wait_after_load(
                os.environ["SLLM_EP4_PROBE_DIR"], os.environ["SLLM_EP4_PROBE_NAMESPACE"],
                self.parallel_config.data_parallel_rank,
                self.parallel_config.data_parallel_size, timeout, self._startup_trace,
            )
        return result

    def determine_available_memory(self, *args, **kwargs):
        with self._startup_trace.step("worker.determine_available_memory"):
            return super().determine_available_memory(*args, **kwargs)

    def initialize_from_config(self, *args, **kwargs):
        with self._startup_trace.step("worker.initialize_from_config"):
            return super().initialize_from_config(*args, **kwargs)

    def compile_or_warm_up_model(self, *args, **kwargs):
        with self._startup_trace.step("worker.compile_or_warm_up_model"):
            return super().compile_or_warm_up_model(*args, **kwargs)

    def shutdown(self, *args, **kwargs):
        try:
            with self._startup_trace.step("worker.shutdown"):
                return super().shutdown(*args, **kwargs)
        finally:
            self._startup_trace.close()
