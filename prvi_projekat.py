import json
import threading
import os
import time
import queue
from collections import defaultdict
from typing import Dict, List, Set, Optional


class Node:
    def __init__(self, node_id: str, deps: List[str], action: Optional[dict],
                 outputs: List[str], resources: Dict[str, float], inputs: Optional[List[str]] = None):
        self.id = node_id
        self.deps = deps
        self.action = action
        self.outputs = outputs
        self.inputs = inputs or []
        self.resources = resources or {}
        self.state = "PENDING"
        self.dependencies: List['Node'] = []
        self.dependents: List['Node'] = []
        self.pending_deps_count = 0
        self.last_error: Optional[str] = None
        self.lock = threading.RLock()

    def is_meta(self) -> bool:
        return (not self.action) and (not self.outputs)

    def add_dependency(self, node: 'Node'):
        self.dependencies.append(node)
        node.dependents.append(self)
        self.pending_deps_count += 1

    def mark_dependency_done(self):
        to_cascade = []
        with self.lock:
            self.pending_deps_count -= 1
            if self.pending_deps_count == 0:
                if self.is_meta():
                    self.state = "DONE"
                    to_cascade = list(self.dependents)
                elif self.state == "PENDING":
                    self.state = "READY"
        for dep in to_cascade:
            dep.mark_dependency_done()

    def is_ready(self) -> bool:
        with self.lock:
            return self.state == "READY"

    def mark_done(self):
        with self.lock:
            self.state = "DONE"

    def mark_failed(self, error: str):
        with self.lock:
            self.state = "FAILED"
            self.last_error = error

    def reset(self):
        with self.lock:
            self.pending_deps_count = len(self.dependencies)
            self.last_error = None
            if self.pending_deps_count == 0:
                if self.is_meta():
                    self.state = "DONE"
                else:
                    self.state = "READY"
            else:
                self.state = "PENDING"


class Task:
    def __init__(self, func, args=(), callback=None, callback_args=None,
                 err_callback=None, err_args=None):
        self.func = func
        self.args = args
        self.callback = callback
        self.callback_args = callback_args or ()
        self.err_callback = err_callback
        self.err_args = err_args or ()
        self.future = Future()


class Future:
    def __init__(self):
        self._result = None
        self._exception = None
        self._condition = threading.Condition()
        self._done = False

    def set_result(self, result):
        with self._condition:
            self._result = result
            self._done = True
            self._condition.notify_all()

    def set_exception(self, exception):
        with self._condition:
            self._exception = exception
            self._done = True
            self._condition.notify_all()

    def done(self) -> bool:
        with self._condition:
            return self._done

    def result(self, timeout=None):
        with self._condition:
            end_time = None if timeout is None else (time.time() + timeout)
            while not self._done:
                remaining = None if end_time is None else (end_time - time.time())
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Future result timeout")
                self._condition.wait(remaining)
            if self._exception:
                raise self._exception
            return self._result

    def exception(self, timeout=None):
        with self._condition:
            end_time = None if timeout is None else (time.time() + timeout)
            while not self._done:
                remaining = None if end_time is None else (end_time - time.time())
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Future exception timeout")
                self._condition.wait(remaining)
            return self._exception


class RafThreadPool:
    def __init__(self, max_workers: int):
        self.max_workers = max_workers or 1
        self.task_queue = queue.Queue()
        self.workers: List[threading.Thread] = []
        self.closed = False
        self.terminated = False
        self._active_count = 0
        self._lock = threading.RLock()

        for i in range(self.max_workers):
            t = threading.Thread(target=self._worker_loop, name=f"Worker-{i}", daemon=True)
            t.start()
            self.workers.append(t)

    def _worker_loop(self):
        while True:
            try:
                try:
                    task = self.task_queue.get(timeout=0.5)
                except queue.Empty:
                    if self.closed or self.terminated:
                        break
                    continue

                if task is None:  # sentinel
                    self.task_queue.task_done()
                    break

                with self._lock:
                    self._active_count += 1

                try:
                    result = task.func(*task.args)
                    task.future.set_result(result)
                    if task.callback:
                        try:
                            task.callback(result, *task.callback_args)
                        except Exception as cb_ex:
                            task.future.set_exception(cb_ex)
                            if task.err_callback:
                                try:
                                    task.err_callback(cb_ex, *task.err_args)
                                except Exception:
                                    pass
                except Exception as e:
                    task.future.set_exception(e)
                    if task.err_callback:
                        try:
                            task.err_callback(e, *task.err_args)
                        except Exception:
                            pass
                finally:
                    with self._lock:
                        self._active_count -= 1
                    self.task_queue.task_done()
            except Exception:
                pass

    def apply_async(self, func, args=(), callback=None, callback_args=None,
                    err_callback=None, err_args=None) -> Future:
        if self.closed:
            raise RuntimeError("pool is closed")
        task = Task(func, args, callback, callback_args, err_callback, err_args)
        self.task_queue.put(task)
        return task.future

    def close(self):
        self.closed = True
        for _ in range(self.max_workers):
            self.task_queue.put(None)

    def join(self):
        self.task_queue.join()

    def terminate(self):
        self.terminated = True
        for _ in range(self.max_workers):
            self.task_queue.put(None)
        while True:
            try:
                task = self.task_queue.get_nowait()
                if task is not None and isinstance(task, Task):
                    if task.err_callback:
                        try:
                            task.err_callback(RuntimeError("Task terminated"), *task.err_args)
                        except Exception:
                            pass
                    task.future.set_exception(RuntimeError("Task terminated"))
                self.task_queue.task_done()
            except queue.Empty:
                break

    def num_active(self):
        with self._lock:
            return self._active_count

    def is_closed(self):
        return self.closed


class Planner:
    def __init__(self, target: str, nodes: Dict[str, Node], thread_pool: RafThreadPool,
                 res_total: Dict[str, float], res_used: Dict[str, float],
                 res_lock: threading.RLock, res_cv: threading.Condition):
        self.target = target
        self.nodes = nodes
        self.thread_pool = thread_pool
        self.res_total = res_total
        self.res_used = res_used
        self.res_lock = res_lock
        self.res_cv = res_cv

        self.active = True
        self.completed_nodes = 0
        self.total_nodes = 0
        self.futures: List[Future] = []
        self.output_queue = queue.Queue()  # poruke za glavnu nit

    def _propagate_failure(self, failed: Node, reason: str):
        stack = list(failed.dependents)
        visited = set()
        while stack:
            n = stack.pop()
            if n in visited:
                continue
            visited.add(n)
            with n.lock:
                if n.state in ("PENDING", "READY", "RUNNING"):
                    n.state = "FAILED"
                    n.last_error = f"dependency failed: {failed.id}; {reason}"
            self.completed_nodes += 1
            stack.extend(n.dependents)

    def _normalize_relevant_subgraph(self, relevant_nodes: Set['Node']):
        for n in relevant_nodes:
            cnt = 0
            for d in n.dependencies:
                if d in relevant_nodes and d.state != "DONE":
                    cnt += 1
            with n.lock:
                n.pending_deps_count = cnt
                if cnt == 0:
                    if n.is_meta():
                        n.state = "DONE"
                    elif n.state == "PENDING":
                        n.state = "READY"

        self.completed_nodes = sum(1 for n in relevant_nodes if n.state in ("DONE", "FAILED"))

    def _all_terminal(self, nodes: Set['Node']) -> bool:
        for n in nodes:
            with n.lock:
                if n.state not in ("DONE", "FAILED"):
                    return False
        return True

    def build(self):
        try:
            if self.target not in self.nodes:
                self.output_queue.put(f"Unknown target: {self.target}")
                return

            target_node = self.nodes[self.target]
            relevant_nodes = self._get_relevant_nodes(target_node)
            self.total_nodes = len(relevant_nodes)

            self._normalize_relevant_subgraph(relevant_nodes)

            self.output_queue.put(f"Starting build for target '{self.target}' with {self.total_nodes} nodes")

            while self.active and not self._all_terminal(relevant_nodes):
                ready = self._get_ready_nodes(relevant_nodes)
                dispatched = False

                for node in ready:
                    if not self.active:
                        break
                    if self._try_dispatch_node(node):
                        dispatched = True

                if not dispatched and self.active:
                    if self._all_terminal(relevant_nodes):
                        break
                    with self.res_cv:
                        self.res_cv.wait()

            if self.active:
                if target_node.state == "DONE":
                    self.output_queue.put(f"Build '{self.target}' completed successfully!")
                else:
                    self.output_queue.put(f"Build '{self.target}' finished with failures")
            else:
                self.output_queue.put(f"Build '{self.target}' cancelled")
        except Exception as e:
            self.output_queue.put(f"Build error: {e}")
        finally:
            self.output_queue.put(None)

    def _try_dispatch_node(self, node: Node) -> bool:
        if node.is_meta():
            return False

        need_cpu = int(node.resources.get("CPU", 0))
        need_ram = float(node.resources.get("RAM", 0.0))

        with node.lock:
            if node.state != "READY":
                return False
            with self.res_lock:
                if not self._has_capacity(need_cpu, need_ram):
                    return False
                self.res_used["CPU"] += need_cpu
                self.res_used["RAM"] += need_ram
                node.state = "RUNNING"

        self.output_queue.put(f"Starting: {node.id}")

        fut = self.thread_pool.apply_async(
            func=self._execute_node,
            args=(node,),
            callback=self._on_node_success,
            callback_args=(node, need_cpu, need_ram),
            err_callback=self._on_node_failure,
            err_args=(node, need_cpu, need_ram)
        )
        self.futures.append(fut)
        return True

    def _has_capacity(self, need_cpu: int, need_ram: float) -> bool:
        return (self.res_used["CPU"] + need_cpu <= self.res_total["CPU"] and
                self.res_used["RAM"] + need_ram <= self.res_total["RAM"])

    def _get_relevant_nodes(self, target: Node) -> Set[Node]:
        visited: Set[Node] = set()
        stack = [target]
        while stack:
            n = stack.pop()
            if n not in visited:
                visited.add(n)
                stack.extend(n.dependencies)
        return visited

    def _get_ready_nodes(self, nodes: Set[Node]) -> List[Node]:
        return [n for n in nodes if n.is_ready()]

    def _execute_node(self, node: Node):
        act = node.action or {}
        tp = act.get("type")

        def _touch_outputs(content: str = ""):
            for p in (node.outputs or []):
                if p:
                    d = os.path.dirname(p)
                    if d:
                        os.makedirs(d, exist_ok=True)
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(content)

        if tp == "shell":
            import subprocess
            cmd = act.get("cmd")
            if not cmd:
                _touch_outputs(f"{node.id}: no cmd\n")
                return f"Shell executed (empty): {node.id}"
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"shell failed ({node.id}): {res.stderr.strip()}")
            _touch_outputs(res.stdout or f"{node.id}: ok\n")
            return f"Shell executed: {cmd}"

        elif tp == "py":
            code = act.get("code", "")
            ns = {"time": __import__("time"), "os": os}
            try:
                exec(code, ns, ns)
            except Exception as e:
                raise RuntimeError(f"py action failed ({node.id}): {e}") from e
            result = ns.get("result", f"{node.id} done")
            _touch_outputs(str(result) + "\n")
            return f"Python executed for {node.id}: {result}"

        else:
            time.sleep(0.05)
            _touch_outputs(f"{node.id}: virtual done\n")
            return f"Virtual node {node.id} done"

    def _on_node_success(self, _result, node: Node, need_cpu: int, need_ram: float):
        node.mark_done()
        self.output_queue.put(f"Completed: {node.id}")
        with self.res_lock:
            self.res_used["CPU"] -= need_cpu
            self.res_used["RAM"] -= need_ram
            self.res_cv.notify_all()
        for dep in node.dependents:
            dep.mark_dependency_done()
        self.completed_nodes += 1

    def _on_node_failure(self, error, node: Node, need_cpu: int, need_ram: float):
        node.mark_failed(str(error))
        self.output_queue.put(f"Failed: {node.id} - {error}")
        with self.res_lock:
            self.res_used["CPU"] -= need_cpu
            self.res_used["RAM"] -= need_ram
            self.res_cv.notify_all()
        self._propagate_failure(node, str(error))
        self.completed_nodes += 1

    def cancel(self):
        self.active = False
        with self.res_cv:
            self.res_cv.notify_all()

    def get_output(self):
        try:
            return self.output_queue.get_nowait()
        except queue.Empty:
            return None


class BuildSystem:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.capacity = {"CPU": 0, "RAM": 0.0}
        self.targets: List[str] = []
        self.thread_pool: Optional[RafThreadPool] = None
        self.planners: List[Planner] = []
        self.system_lock = threading.RLock()

        self.res_total = {"CPU": 0, "RAM": 0.0}
        self.res_used = {"CPU": 0, "RAM": 0.0}
        self.res_lock = threading.RLock()
        self.res_cv = threading.Condition(self.res_lock)

    def clean_json_data(self, data):
        if isinstance(data, dict):
            return {k.strip(): self.clean_json_data(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self.clean_json_data(x) for x in data]
        return data

    def _resolve_target_locked(self, target: str) -> Optional[str]:
        if target in self.nodes:
            return target
        if target in self.targets and target in self.nodes:
            return target
        return None

    def collect_planner_outputs(self):
        outputs = []
        with self.system_lock:
            for planner in self.planners[:]:
                planner_output = planner.get_output()
                while planner_output is not None:
                    outputs.append(planner_output)
                    planner_output = planner.get_output()
        return outputs

    def cmd_load(self, json_path: str) -> List[str]:
        output = []
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            data = self.clean_json_data(raw)

            if "capacity" not in data or "nodes" not in data:
                output.append("Error: Missing required fields in JSON")
                return output

            capacity = data["capacity"]
            nodes_data = data["nodes"]
            self.targets = data.get("targets", [])

            cpu_total = int(capacity.get("CPU", 0))
            ram_total = float(capacity.get("RAM", 0.0))

            new_nodes: Dict[str, Node] = {}
            for nd in nodes_data:
                node = Node(
                    node_id=nd["id"],
                    deps=nd.get("deps", []),
                    action=nd.get("action"),
                    outputs=nd.get("outputs", []),
                    resources=nd.get("resources", {}),
                    inputs=nd.get("inputs", []),
                )
                new_nodes[node.id] = node

            for nd in nodes_data:
                node = new_nodes[nd["id"]]
                for depid in nd.get("deps", []):
                    if depid in new_nodes:
                        node.add_dependency(new_nodes[depid])
                    else:
                        output.append(f"Warning: Dependency '{depid}' not found for node '{node.id}'")

            for node in new_nodes.values():
                if node.pending_deps_count == 0:
                    with node.lock:
                        if node.is_meta():
                            node.state = "DONE"
                        else:
                            node.state = "READY"

            for node in new_nodes.values():
                need_cpu = int(node.resources.get("CPU", 0))
                need_ram = float(node.resources.get("RAM", 0.0))
                if need_cpu > cpu_total or need_ram > ram_total:
                    output.append(
                        f"Error: Node '{node.id}' exceeds capacity "
                        f"(needs CPU={need_cpu}, RAM={need_ram}; cap CPU={cpu_total}, RAM={ram_total})")
                    return output

            with self.system_lock:
                self.nodes = new_nodes
                self.capacity = {"CPU": cpu_total, "RAM": ram_total}
                self.res_total = {"CPU": cpu_total, "RAM": ram_total}
                self.res_used = {"CPU": 0, "RAM": 0.0}

                if self.thread_pool:
                    self.thread_pool.terminate()
                    self.thread_pool.close()
                    self.thread_pool.join()
                self.thread_pool = RafThreadPool(max_workers=cpu_total if cpu_total > 0 else 1)

            output.append(f"Loaded {len(self.nodes)} nodes, ThreadPool workers: {cpu_total}")

        except Exception as e:
            output.append(f"Load error: {e}")

        return output

    def cmd_build(self, target: str) -> List[str]:
        output = []
        try:
            with self.system_lock:
                target_node_id = self._resolve_target_locked(target)
                if not target_node_id:
                    return [f"Unknown target: {target}"]

            planner = Planner(
                target_node_id, self.nodes, self.thread_pool,
                self.res_total, self.res_used, self.res_lock, self.res_cv
            )

            with self.system_lock:
                self.planners.append(planner)

            def run_planner():
                try:
                    planner.build()
                finally:
                    with self.system_lock:
                        if planner in self.planners:
                            self.planners.remove(planner)

            threading.Thread(target=run_planner, name=f"Planner-{target_node_id}", daemon=True).start()
            output.append(f"Build started for target '{target}'")

        except Exception as e:
            output.append(f"Build start error: {e}")

        return output

    def cmd_stats(self) -> List[str]:
        output = []
        try:
            with self.system_lock:
                status_counts = defaultdict(int)
                for node in self.nodes.values():
                    with node.lock:
                        status_counts[node.state] += 1

                output.append(f"Total Nodes: {len(self.nodes)}")
                output.append("Status Counts:")
                output.append(f"  PENDING: {status_counts['PENDING']}")
                output.append(f"  READY: {status_counts['READY']}")
                output.append(f"  RUNNING: {status_counts['RUNNING']}")
                output.append(f"  DONE: {status_counts['DONE']}")
                output.append(f"  FAILED: {status_counts['FAILED']}")
                output.append(f"Active Threads: {self.thread_pool.num_active() if self.thread_pool else 0}")
                output.append(f"Active Planners: {len(self.planners)}")
                output.append(f"CPU used: {self.res_used['CPU']}/{self.res_total['CPU']}")
                output.append(f"RAM used: {self.res_used['RAM']}/{self.res_total['RAM']}")

        except Exception as e:
            output.append(f"Stats error: {e}")

        return output

    def cmd_describe(self, node_id: str) -> List[str]:
        output = []
        try:
            if node_id not in self.nodes:
                output.append(f"Error: Node '{node_id}' not found")
                return output

            node = self.nodes[node_id]
            with node.lock:
                dep_ids = [d.id for d in node.dependencies]
                dependent_ids = [d.id for d in node.dependents]
                output.append(f"Node: {node.id}")
                output.append(f"Status: {node.state}")
                output.append(f"Pending Dependencies: {node.pending_deps_count}")
                output.append(f"Dependencies: {dep_ids}")
                output.append(f"Dependents: {dependent_ids}")
                output.append(f"Deps (IDs): {node.deps}")
                output.append(f"Inputs: {node.inputs}")
                output.append(f"Outputs: {node.outputs}")
                output.append(f"Resources: {node.resources}")
                output.append(f"Last Error: {node.last_error or 'None'}")
                output.append(f"Action: {node.action}")

        except Exception as e:
            output.append(f"Describe error: {e}")

        return output

    def cmd_clean(self, confirmed: bool = False) -> List[str]:
        output = []
        try:
            with self.system_lock:
                if self.planners:
                    output.append("Error: Build in progress, cannot clean")
                    return output

            if not confirmed:
                output.append("confirm:Da li ste sigurni? (yes/no)")
                return output

            deleted = 0
            for node in self.nodes.values():
                for outp in node.outputs:
                    try:
                        if outp and os.path.exists(outp):
                            os.remove(outp)
                            output.append(f"Deleted: {outp}")
                            deleted += 1
                    except Exception as e:
                        output.append(f"Error deleting {outp}: {e}")

            for node in self.nodes.values():
                node.reset()

            output.append(f"Clean completed. Deleted {deleted} files.")

        except Exception as e:
            output.append(f"Clean error: {e}")

        return output

    def cmd_cancel(self) -> List[str]:
        output = []
        try:
            with self.system_lock:
                if not self.planners:
                    output.append("No build in progress")
                    return output

                for p in list(self.planners):
                    p.cancel()

                if self.thread_pool:
                    self.thread_pool.terminate()
                    self.thread_pool.close()
                    self.thread_pool.join()

                cpu_total = self.capacity["CPU"]
                self.thread_pool = RafThreadPool(max_workers=cpu_total if cpu_total > 0 else 1)

                self.planners.clear()

                output.append("Build cancelled")

        except Exception as e:
            output.append(f"Cancel error: {e}")

        return output


def main():
    system = BuildSystem()
    print("Build System Ready. Commands: load <json>, build <target>, clean, stats, describe <id>, cancel, exit")

    def planner_output_worker():
        while True:
            outputs = system.collect_planner_outputs()
            for output_line in outputs:
                print(output_line)
            time.sleep(0.05)

    threading.Thread(target=planner_output_worker, name="PlannerOutputWorker", daemon=True).start()

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nUse 'exit' to quit.")
            continue
        if not line:
            continue

        parts = line.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == "exit":
            with system.system_lock:
                if system.planners:
                    for p in list(system.planners):
                        p.cancel()
                    if system.thread_pool:
                        system.thread_pool.terminate()
                        system.thread_pool.close()
                        system.thread_pool.join()
                    cpu_total = system.capacity["CPU"]
                    system.thread_pool = RafThreadPool(max_workers=cpu_total if cpu_total > 0 else 1)
                    system.planners.clear()
            if system.thread_pool:
                system.thread_pool.close()
                system.thread_pool.join()
            return

        def run_command():
            try:
                if cmd == "load" and args:
                    return system.cmd_load(args[0])
                elif cmd == "build" and args:
                    return system.cmd_build(args[0])
                elif cmd == "stats":
                    return system.cmd_stats()
                elif cmd == "describe" and args:
                    return system.cmd_describe(args[0])
                elif cmd == "clean":
                    if args and args[0].lower() == "yes":
                        return system.cmd_clean(confirmed=True)
                    else:
                        return system.cmd_clean(confirmed=False)
                elif cmd == "cancel":
                    return system.cmd_cancel()
                else:
                    return ["Error: Unknown command or missing arguments"]
            except Exception as e:
                return [f"Command error: {e}"]

        cmd_queue = queue.Queue()

        def command_wrapper():
            result = run_command()
            if isinstance(result, list):
                for line in result:
                    cmd_queue.put(line)
            cmd_queue.put(None)

        threading.Thread(target=command_wrapper, daemon=True).start()

        while True:
            output_line = cmd_queue.get()
            if output_line is None:
                break
            elif output_line.startswith("confirm:"):
                prompt = output_line[8:]
                response = input(f"{prompt} ")
                if response.strip().lower() == "yes":
                    def clean_confirmed():
                        result = system.cmd_clean(confirmed=True)
                        for line in result:
                            cmd_queue.put(line)
                        cmd_queue.put(None)
                    threading.Thread(target=clean_confirmed, daemon=True).start()
                else:
                    cmd_queue.put("Clean cancelled")
                    cmd_queue.put(None)
            else:
                print(output_line)


if __name__ == "__main__":
    main()
