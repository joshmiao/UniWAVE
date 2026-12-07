"""Local UniWAVE policy server with small dynamic inference batches.

The protocol intentionally uses ``multiprocessing.connection``: RoboTwin and
the policy process run on the same trusted node, so no additional networking
dependency is needed.  Never expose this pickle-based protocol off localhost.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import yaml
from uniwave.evaluation.robotwin.errors import PolicyActionError


LOGGER = logging.getLogger("uniwave_batch_server")
DEFAULT_HOST = "127.0.0.1"
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class BatchPredictor(Protocol):
    def predict_chunks(
        self,
        observations: Sequence[dict[str, Any]],
        instructions: Sequence[str],
    ) -> np.ndarray: ...


def _authkey(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("RPC config 'authkey' must be a non-empty string.")
    return value.encode("utf-8")


def _endpoint(config: Mapping[str, Any]) -> tuple[str, int, bytes]:
    host = str(config.get("host", DEFAULT_HOST))
    if host not in _LOCAL_HOSTS:
        raise ValueError(
            f"UniWAVE RPC is localhost-only; host must be one of {_LOCAL_HOSTS}, got {host!r}."
        )
    port = int(config["port"])
    if not 0 <= port <= 65535:
        raise ValueError(f"RPC port must be in [0,65535], got {port}.")
    return host, port, _authkey(config.get("authkey"))


def rpc_call(
    *,
    host: str,
    port: int,
    authkey: str,
    request: Mapping[str, Any],
    timeout_s: float,
) -> Any:
    """Make one authenticated localhost RPC and return its result."""
    if host not in _LOCAL_HOSTS:
        raise ValueError(f"UniWAVE RPC client refuses non-local host {host!r}.")
    timeout_s = float(timeout_s)
    if timeout_s <= 0:
        raise ValueError(f"RPC timeout must be positive, got {timeout_s}.")
    connection = Client((host, int(port)), authkey=_authkey(authkey))
    try:
        connection.send(dict(request))
        if not connection.poll(timeout_s):
            raise TimeoutError(
                f"UniWAVE RPC {request.get('op', '<unknown>')!r} timed out after {timeout_s}s."
            )
        response = connection.recv()
    finally:
        connection.close()
    if not isinstance(response, dict) or not isinstance(response.get("ok"), bool):
        raise RuntimeError(f"Malformed UniWAVE RPC response: {type(response).__name__}.")
    if not response["ok"]:
        error_type = str(response.get("error_type", "RemoteError"))
        message = str(response.get("error", "unknown remote error"))
        raise RuntimeError(f"UniWAVE server {error_type}: {message}")
    return response.get("result")


@dataclass
class _PendingRequest:
    observation: dict[str, Any]
    instruction: str
    metadata: dict[str, Any] | None = None
    enqueued_at: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    result: np.ndarray | None = None
    error: Exception | None = None


class FatalCUDAError(RuntimeError):
    """A device fault that must not be retried on the same CUDA context."""


def _fatal_cuda_error(error: Exception) -> bool:
    message = str(error).lower()
    return isinstance(error, RuntimeError) and "cuda" in message and any(
        text in message for text in ("device-side assert triggered", "an illegal memory access was encountered")
    )


class DynamicBatcher:
    """Serialize GPU forwards and combine requests until size or wait threshold."""

    def __init__(
        self,
        predictor: BatchPredictor,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 100.0,
    ) -> None:
        self.predictor = predictor
        self.max_batch_size = int(max_batch_size)
        self.max_wait_s = float(max_wait_ms) / 1000.0
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive.")
        if self.max_wait_s < 0:
            raise ValueError("max_wait_ms must be non-negative.")
        self._queue: queue.Queue[_PendingRequest | None] = queue.Queue()
        self._closed = threading.Event()
        self._admission_lock = threading.Lock()
        self.fatal_error: FatalCUDAError | None = None
        self.on_fatal = None
        self._worker = threading.Thread(
            target=self._worker_loop, name="uniwave-dynamic-batcher", daemon=True
        )
        self._worker.start()

    def predict(self, observation: dict[str, Any], instruction: str, metadata=None) -> np.ndarray:
        if not isinstance(observation, dict):
            raise TypeError(
                f"RoboTwin observation must be a dict, got {type(observation).__name__}."
            )
        request = _PendingRequest(observation=observation, instruction=str(instruction),metadata=metadata)
        with self._admission_lock:
            if self.fatal_error is not None:
                raise self.fatal_error
            if self._closed.is_set():
                raise RuntimeError("UniWAVE dynamic batcher is closed.")
            self._queue.put(request)
        request.done.wait()
        if request.error is not None:
            raise request.error
        if request.result is None:
            raise RuntimeError("UniWAVE batcher completed without a result.")
        return request.result

    @staticmethod
    def _split_results(results: Any, expected: int) -> list[np.ndarray]:
        if isinstance(results,list) and any(isinstance(value,Exception) for value in results):
            if len(results)!=expected:raise ValueError('Per-member result count differs from batch')
            return [value if isinstance(value,Exception) else DynamicBatcher._split_results(np.asarray(value)[None],1)[0] for value in results]
        array = np.asarray(results)
        if array.ndim != 3 or array.shape[0] != expected or array.shape[2] != 16:
            raise PolicyActionError(
                "predict_chunks must return [B,T,16], got "
                f"{array.shape} for B={expected}."
            )
        if not np.isfinite(array).all():
            raise PolicyActionError("predict_chunks returned non-finite actions.")
        return [np.asarray(array[index], dtype=np.float32) for index in range(expected)]

    def _run_predict(self, requests: list[_PendingRequest]) -> list[np.ndarray]:
        results = self.predictor.predict_chunks(
            [r.observation for r in requests], [r.instruction for r in requests])
        return self._split_results(results, len(requests))

    def _process_batch(self, requests: list[_PendingRequest]) -> None:
        try:
            results = self._run_predict(requests)
        except Exception as batch_error:
            if _fatal_cuda_error(batch_error):
                self._fail_device(requests, batch_error)
                return
            if getattr(batch_error,'policy_failure',False) is True:
                for request in requests:
                    request.error=batch_error;request.done.set()
                return
            # Preprocessing is intentionally stateless.  If one malformed
            # request poisons a batch, retry each item so the other clients
            # still receive their chunks; the normal path remains one forward.
            LOGGER.warning(
                "Batch of %d failed (%s); isolating requests.",
                len(requests),
                batch_error,
            )
            for index, request in enumerate(requests):
                try:
                    value = self._run_predict([request])[0]
                    if isinstance(value,Exception):
                        if _fatal_cuda_error(value):
                            self._fail_device(requests[index:],value);return
                        request.error=value
                    else:request.result=value
                except Exception as request_error:
                    if _fatal_cuda_error(request_error):
                        self._fail_device(requests[index:], request_error)
                        return
                    request.error = request_error
                finally:
                    request.done.set()
            return

        for index,(request,result) in enumerate(zip(requests,results,strict=True)):
            if isinstance(result,Exception) and _fatal_cuda_error(result):
                self._fail_device(requests[index:],result);return
            if isinstance(result,Exception):request.error=result
            else:request.result=result
            request.done.set()

    def _fail_device(self, requests, error):
        LOGGER.error("Unrecoverable CUDA fault; stopping this model server: %s", error)
        with self._admission_lock:
            self.fatal_error = FatalCUDAError(str(error))
            self._closed.set()
            pending = list(requests)
            while True:
                try:
                    request = self._queue.get_nowait()
                except queue.Empty:
                    break
                if request is not None:
                    pending.append(request)
            for request in pending:
                request.error = self.fatal_error
                request.done.set()
        if self.on_fatal is not None:
            self.on_fatal()

    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            requests = [first]
            stop_after_batch = False

            # Requests can accumulate while the previous GPU forward is in
            # flight.  Drain that backlog before consulting the first queued
            # request's (possibly already expired) batching deadline.
            while len(requests) < self.max_batch_size:
                try:
                    request = self._queue.get_nowait()
                except queue.Empty:
                    break
                if request is None:
                    stop_after_batch = True
                    break
                requests.append(request)

            deadline = first.enqueued_at + self.max_wait_s
            while not stop_after_batch and len(requests) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if request is None:
                    stop_after_batch = True
                    break
                requests.append(request)
            LOGGER.info(
                "Dispatching UniWAVE batch size=%d wait_ms=%.1f",
                len(requests),
                (time.monotonic() - first.enqueued_at) * 1000.0,
            )
            self._process_batch(requests)
            if stop_after_batch or self.fatal_error is not None:
                return

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._queue.put(None)
        self._worker.join()


class DynamicBatchRPCServer:
    """Thread-per-client localhost RPC front end around one GPU batcher."""

    def __init__(
        self,
        predictor: BatchPredictor,
        *,
        host: str = DEFAULT_HOST,
        port: int,
        authkey: str,
        max_batch_size: int = 8,
        max_wait_ms: float = 100.0,
    ) -> None:
        if host not in _LOCAL_HOSTS:
            raise ValueError(f"UniWAVE RPC server refuses non-local host {host!r}.")
        self.host = host
        self.port = int(port)
        self.authkey = _authkey(authkey)
        self.batcher = DynamicBatcher(
            predictor,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.bound_address: tuple[str, int] | None = None
        self._listener: Listener | None = None
        self._client_threads: list[threading.Thread] = []
        self._client_connections: list[Connection] = []
        self._clients_lock = threading.Lock()
        self.batcher.on_fatal = self.request_shutdown

    def _wake_accept(self) -> None:
        if self.bound_address is None:
            return
        try:
            connection = Client(self.bound_address, authkey=self.authkey)
            connection.close()
        except (ConnectionError, OSError, EOFError):
            pass

    def request_shutdown(self) -> None:
        if self.stopped.is_set():
            return
        self.stopped.set()
        threading.Thread(target=self._wake_accept, daemon=True).start()

    @staticmethod
    def _error_response(error: Exception) -> dict[str, Any]:
        return {
            "ok": False,
            "error_type": type(error).__name__,
            "error_kind": "policy_action" if getattr(error,"policy_failure",False) is True else "infrastructure_or_input",
            "error": str(error),
        }

    def _dispatch(self, message: Any) -> tuple[dict[str, Any], bool]:
        if not isinstance(message, dict):
            raise TypeError("UniWAVE RPC request must be a dict.")
        op = message.get("op")
        if op == "ping":
            return {
                "ok": True,
                "result": {"status": "ready", "address": self.bound_address},
            }, False
        if op == "predict":
            if "observation" not in message or "instruction" not in message:
                raise ValueError("predict requires observation and instruction.")
            result = self.batcher.predict(
                message["observation"], str(message["instruction"]), message.get("query")
            )
            return {"ok": True, "result": result}, False
        if op == "shutdown":
            return {"ok": True, "result": {"status": "stopping"}}, True
        raise ValueError(f"Unknown UniWAVE RPC operation: {op!r}.")

    def _handle_client(self, connection: Connection) -> None:
        sessions = set()
        try:
            while True:
                try:
                    message = connection.recv()
                except EOFError:
                    return
                should_shutdown = False
                try:
                    if isinstance(message,dict) and isinstance(message.get('query'),dict):
                        sessions.add(message['query'].get('session_id'))
                    response, should_shutdown = self._dispatch(message)
                except Exception as error:
                    LOGGER.exception("UniWAVE RPC request failed")
                    response = self._error_response(error)
                connection.send(response)
                if should_shutdown:
                    self.request_shutdown()
                    return
        except (BrokenPipeError, ConnectionError, EOFError, OSError):
            return
        finally:
            connection.close()
            with self._clients_lock:
                if connection in self._client_connections:
                    self._client_connections.remove(connection)

    def serve_forever(self) -> None:
        listener = Listener((self.host, self.port), authkey=self.authkey)
        self._listener = listener
        self.bound_address = listener.address
        self.ready.set()
        LOGGER.info("UniWAVE batch RPC ready at %s", self.bound_address)
        try:
            while not self.stopped.is_set():
                try:
                    connection = listener.accept()
                except (OSError, EOFError):
                    if self.stopped.is_set():
                        break
                    raise
                if self.stopped.is_set():
                    connection.close()
                    break
                with self._clients_lock:
                    self._client_connections.append(connection)
                thread = threading.Thread(
                    target=self._handle_client,
                    args=(connection,),
                    name="uniwave-rpc-client",
                    daemon=True,
                )
                self._client_threads.append(thread)
                thread.start()
        finally:
            listener.close()
            with self._clients_lock:
                connections = list(self._client_connections)
            for connection in connections:
                connection.close()
            self.batcher.close()
            for thread in self._client_threads:
                thread.join(timeout=1.0)
            self.stopped.set()
            LOGGER.info("UniWAVE batch RPC stopped")
        if self.batcher.fatal_error is not None:
            raise self.batcher.fatal_error


def _load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Server config must be a YAML/JSON mapping: {config_path}.")
    return data


def _load_predictor(config: Mapping[str, Any]) -> BatchPredictor:
    policy_config = config.get("policy")
    if not isinstance(policy_config, dict):
        raise TypeError("Server config requires a 'policy' mapping.")
    from uniwave.evaluation.robotwin.batch_predictor import get_model
    return get_model(dict(policy_config))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML or JSON server config")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--ping", action="store_true", help="check server readiness")
    control.add_argument("--shutdown", action="store_true", help="stop the local server")
    parser.add_argument("--timeout-s", type=float, default=10.0)
    args = parser.parse_args()

    config = _load_config(args.config)
    host, port, authkey = _endpoint(config)
    if args.ping or args.shutdown:
        result = rpc_call(
            host=host,
            port=port,
            authkey=authkey.decode("utf-8"),
            request={"op": "shutdown" if args.shutdown else "ping"},
            timeout_s=args.timeout_s,
        )
        print(json.dumps(result, sort_keys=True))
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    predictor = _load_predictor(config)
    server = DynamicBatchRPCServer(
        predictor,
        host=host,
        port=port,
        authkey=authkey.decode("utf-8"),
        max_batch_size=int(config.get("max_batch_size", 8)),
        max_wait_ms=float(config.get("max_wait_ms", 100.0)),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.request_shutdown()


if __name__ == "__main__":
    main()
