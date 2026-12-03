"""Thread-safe dynamic batching for fairchem ASE calculations.

One model is resident on each GPU.  Independent ASE optimizers submit energy
and force requests to a small batching thread, which combines the native graph
objects into one fairchem inference call and splits the predictions back out.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress


@dataclass
class _Request:
    atoms: object
    event: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: BaseException | None = None


class BatchedInferenceService:
    """Own a fairchem model and dynamically batch requests by total atoms."""

    def __init__(
        self, calculator, max_batch_atoms: int = 768, batch_wait_ms: float = 3.0
    ):
        if max_batch_atoms < 1:
            raise ValueError('max_batch_atoms must be positive')
        if batch_wait_ms < 0:
            raise ValueError('batch_wait_ms cannot be negative')
        self.calculator = calculator
        self.max_batch_atoms = max_batch_atoms
        self.batch_wait_s = batch_wait_ms / 1000.0
        self._requests: queue.Queue = queue.Queue()
        self._stop = object()
        self._thread = threading.Thread(
            target=self._serve, name='fairchem-batch-server', daemon=True
        )
        self._thread.start()

    def calculator_proxy(self) -> Calculator:
        """Expose the worker calculator through the standard calculator interface.

        Returns:
            The calculator proxy used by callers submitting atomic systems.
        """
        return BatchedFAIRChemCalculator(self)

    def predict(self, atoms) -> dict:
        """Predict outputs and uncertainty for one feature vector.

        Args:
            atoms: Atomic structure submitted for inference.

        Returns:
            Predicted outputs paired with model uncertainty.
        """
        request = _Request(atoms.copy())
        self._requests.put(request)
        request.event.wait()
        if request.error is not None:
            raise request.error
        return request.result

    def close(self):
        """Release worker processes and communication resources.

        Returns:
            None; the service is left closed even when worker shutdown is required.
        """
        if self._thread.is_alive():
            self._requests.put(self._stop)
            self._thread.join()

    def _serve(self):
        deferred = None
        while True:
            first = deferred if deferred is not None else self._requests.get()
            deferred = None
            if first is self._stop:
                return
            batch = [first]
            atoms_in_batch = len(first.atoms)
            deadline = time.monotonic() + self.batch_wait_s
            while atoms_in_batch < self.max_batch_atoms:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    item = self._requests.get(timeout=timeout)
                except queue.Empty:
                    break
                if item is self._stop:
                    deferred = item
                    break
                if atoms_in_batch + len(item.atoms) > self.max_batch_atoms:
                    deferred = item
                    break
                batch.append(item)
                atoms_in_batch += len(item.atoms)
            self._run_batch(batch)

    def _run_batch(self, requests):
        try:
            prepared = []
            for request in requests:
                try:
                    prepared.append((request, self._prepare(request.atoms)))
                except BaseException as exc:
                    request.error = exc
            if len(prepared) > 1:
                self._predict_bisected(prepared)
            elif prepared:
                self._predict_isolated(prepared[0])
        finally:
            for request in requests:
                request.event.set()

    def _predict_bisected(self, items):
        """Run batched inference, bisecting on failure to isolate bad geometries in O(log B)."""
        if len(items) <= 1:
            if items:
                self._predict_isolated(items[0])
            return
        try:
            self._predict_into(items)
        except BaseException:
            mid = len(items) // 2
            self._predict_bisected(items[:mid])
            self._predict_bisected(items[mid:])

    def _prepare(self, atoms):
        if len(atoms) == 0:
            raise ValueError('Atoms object has no atoms inside.')
        self.calculator._check_atoms_pbc(atoms)
        self.calculator.predictor.validate_atoms_data(
            atoms, self.calculator.task_name
        )
        return self.calculator.a2g(atoms)

    def _predict_isolated(self, item):
        request = item[0]
        try:
            self._predict_into([item])
        except BaseException as exc:
            request.result = None
            request.error = exc

    def _predict_into(self, prepared):
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

        requests = [request for request, _ in prepared]
        predictions = self.calculator.predictor.predict(
            atomicdata_list_to_batch([data for _, data in prepared])
        )
        n_systems = len(requests)
        results = []
        atom_offset = 0
        for index, request in enumerate(requests):
            n_atoms = len(request.atoms)
            result = {}
            for key in self.calculator.implemented_properties:
                if key == 'free_energy':
                    continue
                pred = predictions.get(key)
                if pred is None:
                    continue
                array = pred.detach().cpu().numpy()
                if key == 'energy':
                    energy = float(array[index])
                    result['energy'] = result['free_energy'] = energy
                elif key == 'forces':
                    result['forces'] = array[atom_offset : atom_offset + n_atoms]
                elif key == 'stress':
                    stress = array[index] if array.shape[0] == n_systems else array
                    result['stress'] = full_3x3_to_voigt_6_stress(
                        np.asarray(stress).reshape(3, 3)
                    )
            atom_offset += n_atoms
            results.append(result)
        # Publish only after every split succeeded so a retry starts clean.
        for request, result in zip(requests, results):
            request.result = result
            request.error = None


class BatchedFAIRChemCalculator(Calculator):
    """ASE calculator proxy backed by a shared :class:`BatchedInferenceService`."""

    def __init__(self, service: BatchedInferenceService):
        super().__init__()
        self.service = service
        self.implemented_properties = list(service.calculator.implemented_properties)

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        """Evaluate one atomic system through the batched inference service.

        Args:
            atoms: Atomic structure submitted for inference.
            properties: Atomic properties requested from the calculator.
            system_changes: ASE change flags describing invalidated cached results.

        Returns:
            The computed calculate result.
        """
        Calculator.calculate(self, atoms, properties, system_changes)
        self.results = self.service.predict(atoms)
