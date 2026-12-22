# Copyright 2026 Infleqtion, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# This code is part of Qiskit.
#
# (C) Copyright IBM 2021.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
from __future__ import annotations

import numbers
import uuid
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Generic, Union

import general_superstaq as gss
import numpy as np
import qiskit
import qiskit.providers
import qiskit.transpiler.timing_constraints
from general_superstaq.superstaq_client import _SuperstaqClient
from typing_extensions import TypeVar

import qiskit_superstaq as qss

from .superstaq_job import SuperstaqJobV3

if TYPE_CHECKING:
    import numpy.typing as npt
    from _typeshed import SupportsItems

QssCompileResultT_co = TypeVar(
    "QssCompileResultT_co",
    bound=Union[qss.compiler_output.CompilerOutput, SuperstaqJobV3],
    covariant=True,
    default=qss.compiler_output.CompilerOutput,
)


class SuperstaqBackend(qiskit.providers.BackendV2, Generic[QssCompileResultT_co]):
    """This class represents a Superstaq backend."""

    _provider: qss.SuperstaqProvider[QssCompileResultT_co]
    name: str

    def __init__(self, provider: qss.SuperstaqProvider[QssCompileResultT_co], target: str) -> None:
        """Initializes a `SuperstaqBackend`.

        Args:
            provider: Provider for a Superstaq backend.
            target: A string containing the name of a target backend.
        """
        gss.validation.validate_target(target)
        description = f"Superstaq '{target}' backend"

        self._target_info: dict[str, object] | None = None

        super().__init__(provider=provider, name=target, description=description)

    @classmethod
    def _default_options(cls) -> qiskit.providers.Options:
        return qiskit.providers.Options(shots=1000)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, qss.SuperstaqBackend):
            return False

        return self._provider == other._provider and self.name == other.name

    def __hash__(self) -> int:
        return hash((self.name, self._provider))

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}('{self.name}')>"

    @property
    def max_circuits(self) -> int | None:
        """The maximum number of circuits that can be submitted to this backend."""
        return self.target_info().get("max_circuits")

    @property
    def num_qubits(self) -> int:
        target_info = self.target_info()
        return target_info.get("num_qubits", 0)

    @property
    def coupling_map(self) -> qiskit.transpiler.CouplingMap | None:
        """A coupling map generated from the two-qubit gates supported by this backend."""
        target_info = self.target_info()
        if target_info.get("coupling_map") is None:
            return None

        coupling_map = qiskit.transpiler.CouplingMap()
        if target_info.get("num_qubits") is not None:
            for qubit in range(target_info["num_qubits"]):
                coupling_map.add_physical_qubit(qubit)

        for edge in target_info["coupling_map"]:
            coupling_map.add_edge(*edge)

        return coupling_map

    @property
    def target(self) -> qiskit.transpiler.Target:
        """A `qiskit.transpiler.Target` object for this backend."""
        target_info = self.target_info()

        gate_durations: list[tuple[str, Iterable[int] | None, float, str]] = []
        if duration_info := target_info.get("gate_durations"):
            for gate_name, qubit_indicies, duration, unit in duration_info:
                gate_durations.append((gate_name, tuple(qubit_indicies), duration, unit))

        basis_gateset = ["reset", "measure"]
        if native_gate_set := target_info.get("native_gate_set"):
            basis_gateset += list(native_gate_set)

        custom_name_mapping = {
            "acecr": qss.AceCR,
            "dd": qss.DDGate,
            "gr": qiskit.circuit.library.GR,
            "iccx_o0": qss.AQTiCCXGate,
            "GPI": qiskit.circuit.library.RGate(
                np.pi, 2 * np.pi * qiskit.circuit.Parameter("phi"), label="GPI"
            ),
            "GPI2": qiskit.circuit.library.RGate(
                np.pi / 2, 2 * np.pi * qiskit.circuit.Parameter("phi"), label="GPI2"
            ),
            "prx": qiskit.circuit.library.RGate,
            "cc_prx": qiskit.circuit.library.RGate,  # Classically controlled 'prx' gate
            "MS": qiskit.circuit.library.MSGate,
            "ZZ": qiskit.circuit.library.RZZGate,
            "xslow": qiskit.circuit.library.XGate,  # A bit-flip gate with extended duration
            "xx": qiskit.circuit.library.RXXGate,
            "measure_ff": qiskit.circuit.Measure(
                label="measure_ff"
            ),  # Measurement with classical feed-forward
            "barrier": qiskit.circuit.Barrier,
        }
        backend_target = qiskit.transpiler.Target.from_configuration(
            num_qubits=target_info.get("num_qubits"),
            basis_gates=basis_gateset,
            coupling_map=qiskit.transpiler.CouplingMap(
                couplinglist=target_info.get("coupling_map")
            ),
            instruction_durations=qiskit.transpiler.instruction_durations.InstructionDurations(
                gate_durations
            ),
            timing_constraints=qiskit.transpiler.timing_constraints.TimingConstraints(
                acquire_alignment=target_info.get("acquire_alignment", 1),
                granularity=target_info.get("granularity", 1),
                min_length=target_info.get("min_length", 1),
                pulse_alignment=target_info.get("pulse_alignment", 1),
            ),
            dt=target_info.get("dt"),
            custom_name_mapping=custom_name_mapping,
        )
        backend_target.description = self.description
        return backend_target

    # Type check override necessary because `shots` is required for `SuperstaqBackend.run`
    def run(  # ty: ignore[incompatible-method-override]
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        shots: int,
        *,
        method: str | None = None,
        verbatim: bool = False,
        tag: Sequence[str] | str = (),
        metadata: Mapping[str, object] | None = None,
        **kwargs: Any,
    ) -> qss.SuperstaqJob | qss.SuperstaqJobV3:
        """Runs circuits on the stored Superstaq backend.

        Args:
            circuits: A list of circuits to run.
            shots: The number of execution shots (times to run the circuit).
            method:  An optional string that describes the execution method
                (e.g. 'dry-run', 'statevector', etc.).
            verbatim: Run the provided circuit(s) verbatim (i.e. without compilation).
            tag: An identifying tag (or list of tags) which can be used to find this job.
            metadata: Optional other data to store alongside the job.
            kwargs: Other optimization and execution parameters.

        Returns:
            A Superstaq job storing ID and other related info.

        Raises:
            ValueError: If `circuits` contains invalid circuits for submission.
        """
        qss.validation.validate_qiskit_circuits(circuits)
        if isinstance(circuits, qiskit.QuantumCircuit):
            circuits = [circuits]

        if not all(circuit.count_ops().get("measure") for circuit in circuits):
            # TODO: only raise if the run method actually requires samples (and not for e.g. a
            # statevector simulation)
            raise ValueError("Circuit has no measurements to sample.")

        qiskit_circuits = qss.serialization.serialize_circuits(circuits)

        result = self._provider._client.create_job(
            serialized_circuits={"qiskit_circuits": qiskit_circuits},
            repetitions=shots,
            target=self.name,
            method=method,
            verbatim=verbatim,
            tag=tag,
            metadata=metadata,
            **kwargs,
        )

        if isinstance(self._provider._client, _SuperstaqClient):
            # Make a virtual job_id that aggregates all of the individual jobs
            # into a single one that comma-separates the individual jobs.
            if TYPE_CHECKING:
                assert isinstance(result["job_ids"], list)
            job_id = ",".join(result["job_ids"])
            return qss.SuperstaqJob(self, job_id)
        job_id_v3 = result["job_id"]
        if TYPE_CHECKING:
            assert isinstance(job_id_v3, (str, uuid.UUID))
        return qss.SuperstaqJobV3(self._provider._client, job_id_v3)

    def retrieve_job(self, job_id: str | uuid.UUID) -> qss.SuperstaqJob | qss.SuperstaqJobV3:
        """Gets a job that has been created on the Superstaq API.

        Args:
            job_id: The UUID of the job. Jobs are assigned these numbers by the server during the
            creation of the job.

        Returns:
            A `qss.SuperstaqJob` which can be queried for status or results.

        Raises:
            ~gss.SuperstaqServerException: If there was an error accessing the API.
        """
        warnings.warn(
            "The `.retrieve_job()` method of `SuperstaqBackend` has been deprecated, and will be "
            "removed in a future version of qiskit-superstaq. Instead, use the `.get_job()` "
            "method of `SuperstaqProvider`.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(self._provider._client, _SuperstaqClient):
            return qss.SuperstaqJob(self, str(job_id))
        return qss.SuperstaqJobV3(self._provider._client, job_id)

    def compile(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        **kwargs: Any,
    ) -> QssCompileResultT_co:
        """Compiles the given circuit(s) to the backend's native gateset.

        Args:
            circuits: The qiskit.QuantumCircuit(s) to compile.
            kwargs: Other desired compile options.

        Returns:
            For the v0.3.0 API, an asynchronous `qss.SuperstaqJobV3` on which compiled circuits can
            be queried via `.compiled_circuits()`. Otherwise (for the v0.2.0 API), a
            `qss.CompilerOutput` whose .circuit(s) attribute contains the compiled circuit(s).

        Raises:
            ValueError: If this backend does not support compilation.
        """
        if self.name.startswith("ibmq_"):
            return self.ibmq_compile(circuits, **kwargs)

        if self.name.startswith("aqt_"):
            return self.aqt_compile(circuits, **kwargs)

        if self.name.startswith("qscout_"):
            return self.qscout_compile(circuits, **kwargs)

        if self.name.startswith("cq_"):
            return self.cq_compile(circuits, **kwargs)

        request_json = self._get_compile_request_json(circuits, **kwargs)
        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        json_dict = self._provider._client.compile(request_json)
        return self._provider._map_compile_request_to_client_result(
            json_dict,
            legacy_parser=lambda j_dict: qss.compiler_output.read_json(
                j_dict, circuits_is_list, api_version=self._provider._client.api_version
            ),
        )

    def _get_compile_request_json(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        **kwargs: Any,
    ) -> dict[str, str]:
        qss.validation.validate_qiskit_circuits(circuits)
        gss.validation.validate_target(self.name)

        serialized_circuits = qss.serialization.serialize_circuits(circuits)
        options = {**self._provider._client.client_kwargs, **kwargs}
        request_json = {
            "qiskit_circuits": serialized_circuits,
            "target": self.name,
            "options": qss.serialization.to_json(options),
        }
        return request_json

    def aqt_compile(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        *,
        num_eca_circuits: int | None = None,
        random_seed: int | None = None,
        atol: float | None = None,
        gate_defs: Mapping[str, str | npt.NDArray[np.number[Any]] | None] | None = None,
        gateset: Mapping[str, Sequence[Sequence[int]]] | None = None,
        pulses: object = None,
        variables: object = None,
        **kwargs: Any,
    ) -> QssCompileResultT_co:
        """Compiles and optimizes the given circuit(s) for the Advanced Quantum Testbed (AQT).

        AQT is a superconducting transmon quantum computing testbed at Lawrence Berkeley National
        Laboratory. More information can be found at https://aqt.lbl.gov.

        Specifying a nonzero value for `num_eca_circuits` enables compilation with Equivalent
        Circuit Averaging (ECA). See https://arxiv.org/abs/2111.04572 for a description of ECA.

        Args:
            circuits: The circuit(s) to compile.
            num_eca_circuits: Optional number of logically equivalent random circuits to generate
                from each input circuit for Equivalent Circuit Averaging (ECA).
            random_seed: Optional seed used for approximate synthesis and ECA.
            atol: An optional tolerance to use for approximate gate synthesis.
            gate_defs: An optional dictionary mapping names in `qtrl` configs to operations, where
                each operation can be either a unitary matrix or None. More specific associations
                take precedence, for example `{"SWAP": <matrix1>, "SWAP/C5C4": <matrix2>}` implies
                `<matrix1>` for all "SWAP" calibrations except "SWAP/C5C4" (which will instead be
                mapped to `<matrix2>` applied to qubits 4 and 5). Setting any calibration to None
                will disable that calibration.
            gateset: Which gates to use for compilation. Should be a dictionary with entries in the
                for `gate_name: [[1, 2], [3, 4]`, where the keys refer to specific gates, and the
                values indicate which qubit(s) they act upon.
            pulses: Qtrl `PulseManager` or file path for pulse configuration.
            variables: Qtrl `VariableManager` or file path for variable configuration.
            kwargs: Other desired compile options.

        Returns:
            For the v0.2.0 API, a `qss.CompilerOutput` object whose .circuit(s) attribute contains
            the optimized circuits(s). Alternatively for ECA, an object whose .circuits attribute is
            a list (or list of lists) of logically equivalent circuits. If `qtrl` is installed, the
            object's .seq attribute is a qtrl Sequence object containing pulse sequences for each
            compiled circuit. Otherwise (for the v0.3.0 API), an asynchronous `qss.SuperstaqJobV3`
            on which compiled circuits can be queried via `.compiled_circuits()`.

        Raises:
            ValueError: If this is not an AQT backend.
        """
        if not self.name.startswith("aqt_"):
            raise ValueError(f"{self.name!r} is not a valid AQT target.")

        options: dict[str, Any] = {**kwargs}
        if num_eca_circuits is not None:
            gss.validation.validate_integer_param(num_eca_circuits)
            options["num_eca_circuits"] = int(num_eca_circuits)
        if random_seed is not None:
            gss.validation.validate_integer_param(random_seed)
            options["random_seed"] = int(random_seed)
        if atol is not None:
            options["atol"] = float(atol)
        if gate_defs is not None:
            options["gate_defs"] = gate_defs
        if gateset is not None:
            options["gateset"] = gateset
        if pulses or variables:
            options["aqt_configs"] = {
                "pulses": self._provider._qtrl_config_to_yaml_str(pulses),
                "variables": self._provider._qtrl_config_to_yaml_str(variables),
            }

        request_json = self._get_compile_request_json(circuits, **options)
        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        client = self._provider._client
        json_dict = (
            client.aqt_compile(request_json)
            if client.api_version == "v0.2.0"
            else client.compile(request_json)
        )
        return self._provider._map_compile_request_to_client_result(
            json_dict,
            legacy_parser=lambda j_dict: qss.compiler_output.read_json_aqt(
                j_dict, circuits_is_list, num_eca_circuits
            ),
        )

    def ibmq_compile(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        *,
        dynamical_decoupling: bool = True,
        dd_strategy: str = "adaptive",
        **kwargs: Any,
    ) -> QssCompileResultT_co:
        """Compiles and optimizes the given circuit(s) for IBMQ devices.

        Superstaq currently supports the following dynamical decoupling strategies:

        * "standard": Places a single DD sequence in each idle window.

        * "syncopated": Places DD pulses at fixed time intervals, alternating between pulses on
           neighboring qubits in order to mitigate parasitic ZZ coupling errors.

        * "adaptive" (default): Dynamically spaces DD pulses across idle windows with awareness of
           neighboring qubits to achieve the parasitic ZZ coupling mitigation of the "syncopated"
           strategy with fewer pulses and less discretization error.

        See https://superstaq.readthedocs.io/en/latest/optimizations/ibm/ibmq_dd_strategies_qss.html
        for an example of each strategy.

        Args:
            circuits: The qiskit.QuantumCircuit(s) to compile.
            dynamical_decoupling: Applies dynamical decoupling optimization to circuit(s).
            dd_strategy: Method to use for placing dynamical decoupling operations; should be either
                "standard", "syncopated", or "adaptive" (default). See above.
            kwargs: Other desired compile options.

        Returns:
            For the v0.2.0 API, a `qss.CompilerOutput` whose .circuit(s) attribute contains the
            compiled qiskit.QuantumCircuit(s), and whose .pulse_gate_circuit(s) attribute contains
            the corresponding pulse schedule(s) (when available). Otherwise (for the v0.3.0 API), an
            asynchronous `qss.SuperstaqJobV3` on which compiled circuits can be queried via
            `.compiled_circuits()`.

        Raises:
            ValueError: If this is not an IBMQ backend.
        """
        if not self.name.startswith("ibmq_"):
            raise ValueError(f"{self.name!r} is not a valid IBMQ target.")

        options: dict[str, Any] = {**kwargs}

        options["dynamical_decoupling"] = dynamical_decoupling
        options["dd_strategy"] = dd_strategy
        request_json = self._get_compile_request_json(circuits, **options)
        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        json_dict = self._provider._client.compile(request_json)
        return self._provider._map_compile_request_to_client_result(
            json_dict,
            legacy_parser=lambda j_dict: qss.compiler_output.read_json(j_dict, circuits_is_list),
        )

    def qscout_compile(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        *,
        num_eca_circuits: int | None = None,
        mirror_swaps: bool = False,
        base_entangling_gate: str = "xx",
        num_qubits: int | None = None,
        error_rates: SupportsItems[tuple[int, ...], float] | None = None,
        atol: float = 1e-8,
        atol_map: SupportsItems[tuple[int, ...], float] | None = None,
        keep_qubit_order: bool = False,
        random_seed: int | None = None,
        **kwargs: Any,
    ) -> QssCompileResultT_co:
        """Compiles and optimizes the given circuit(s) for the QSCOUT trapped-ion testbed at Sandia
        National Laboratories [1].

        Compiled circuits are returned as both `qiskit.QuantumCircuit` objects and corresponding
        Jaqal [2] programs (strings).

        Specifying a nonzero value for `num_eca_circuits` enables compilation with Equivalent
        Circuit Averaging (ECA). See [3] for a description of ECA.

        References:
            [1] S. M. Clark et al., Engineering the Quantum Scientific Computing Open User
                Testbed, IEEE Transactions on Quantum Engineering Vol. 2, 3102832 (2021).
                https://doi.org/10.1109/TQE.2021.3096480.
            [2] B. Morrison, et al., Just Another Quantum Assembly Language (Jaqal), 2020 IEEE
                International Conference on Quantum Computing and Engineering (QCE), 402-408 (2020).
                https://arxiv.org/abs/2008.08042.
            [3] A. Hashim, et al., Optimized fermionic SWAP networks with equivalent circuit
                averaging for QAOA. Phys. Rev. Research 4, 033028 (2022).
                https://arxiv.org/abs/2111.04572

        Args:
            circuits: The circuit(s) to compile.
            num_eca_circuits: Optional number of logically equivalent random circuits to generate
                from each input circuit for Equivalent Circuit Averaging (ECA).
            mirror_swaps: Whether to use mirror swapping to reduce two-qubit gate overhead.
            base_entangling_gate: The base entangling gate to use: ("xx", "zz", "sxx", or "szz").
                Compilation with the "xx" and "zz" entangling bases will use arbitrary
                parameterized two-qubit interactions, while the "sxx" and "szz" bases will only use
                fixed maximally-entangling rotations. Defaults to "xx".
            num_qubits: An optional number of qubits that should be present in the compiled
                circuit(s) and Jaqal program(s) (otherwise this will be determined from the input).
            error_rates: Optional dictionary assigning relative error rates to pairs of physical
                qubits, in the form `{<qubit_indices>: <error_rate>, ...}` where `<qubit_indices>`
                is a tuple physical qubit indices (ints) and `<error_rate>` is a relative error rate
                for gates acting on those qubits (for example `{(0, 1): 0.3, (1, 2): 0.2}`) . If
                provided, Superstaq will attempt to map the circuit to minimize the total error on
                each qubit.
            atol: Optional tolerance (trace distance bound) used for approximate compilation.
                Superstaq will elide gates which can be approximated within the given tolerance by
                identity operations.
            atol_map: Optional dictionary assigning compilation tolerances to physical qubits, in
                the form `{<qubit_indices>: <atol>, ...}` where `<qubit_indices>` is a tuple of
                physical qubit indices (ints) and `<atol>` is an absolute tolerance (trace distance
                bound) for gates acting on those qubits (for example `{(0, 1): 0.3, (1, 2): 0.2}`).
                If provided, these tolerances will override `atol` for gates on the given qubits.
                Omitted qubit pairs default to `atol`.
            keep_qubit_order: If True, do not reorder input qubits when compiling with ECA.
            random_seed: Used to seed any stochastic compilation passes (especially for ECA).
            kwargs: Other desired `/qscout_compile` options.

        Returns:
            For the v0.2.0 API, a `qss.CompilerOutput` object whose .circuit(s) attribute contains
            optimized `qiskit.QuantumCircuit`(s), and `.jaqal_program` attribute contains the
            corresponding Jaqal program(s). Otherwise (for the v0.3.0 API), an asynchronous
            `qss.SuperstaqJobV3` on which compiled circuits and Jaqal program can be obtained via
            `.compiled_circuits()` and `.jaqal_program()` respectively.

        Raises:
            ValueError: If this is not a QSCOUT backend.
            ValueError: If `base_entangling_gate` is not a valid entangling basis.
            ValueError: If provided `num_qubits` is less than the register size required by
                `circuits`.
        """
        if not self.name.startswith("qscout_"):
            raise ValueError(f"{self.name!r} is not a valid QSCOUT target.")

        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        if isinstance(circuits, qiskit.QuantumCircuit):
            inferred_num_qubits = circuits.num_qubits
        else:
            inferred_num_qubits = max(c.num_qubits for c in circuits)

        options = gss.validation.get_validated_qscout_options(
            inferred_num_qubits,
            num_eca_circuits=num_eca_circuits,
            mirror_swaps=mirror_swaps,
            base_entangling_gate=base_entangling_gate,
            num_qubits=num_qubits,
            error_rates=error_rates,
            atol=atol,
            atol_map=atol_map,
            keep_qubit_order=keep_qubit_order,
            random_seed=random_seed,
            **kwargs,
        )

        request_json = self._get_compile_request_json(circuits, **options)
        client = self._provider._client
        json_dict = (
            client.qscout_compile(request_json)
            if client.api_version == "v0.2.0"
            else client.compile(request_json)
        )
        return self._provider._map_compile_request_to_client_result(
            json_dict,
            legacy_parser=lambda j_dict: qss.compiler_output.read_json_qscout(
                j_dict, circuits_is_list, num_eca_circuits
            ),
        )

    def cq_compile(
        self,
        circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit],
        *,
        grid_shape: tuple[int, int] | None = None,
        control_radius: float = 1.0,
        stripped_cz_rads: float = 0.0,
        **kwargs: Any,
    ) -> QssCompileResultT_co:
        """Compiles and optimizes the given circuit(s) for CQ devices.

        Args:
            circuits: The qiskit.QuantumCircuit(s) to compile.
            grid_shape: Optional fixed dimensions for the rectangular qubit grid (by default the
                actual qubit layout will be pulled from the hardware provider).
            control_radius: The radius with which qubits remain connected
                (ie 1.0 indicates nearest neighbor connectivity).
            stripped_cz_rads: The angle in radians of the stripped cz gate.
            kwargs: Other desired compile options.

        Returns:
            For the v0.3.0 API, an asynchronous `qss.SuperstaqJobV3` on which compiled circuits can
            be queried via `.compiled_circuits()`. Otherwise (for the v0.2.0 API), a
            `qss.CompilerOutput` whose .circuit(s) attribute contains the compiled circuit(s).

        Raises:
            ValueError: If this is not a CQ backend.
        """
        if not self.name.startswith("cq_"):
            raise ValueError(f"{self.name!r} is not a valid CQ target.")

        request_json = self._get_compile_request_json(
            circuits,
            grid_shape=grid_shape,
            control_radius=control_radius,
            stripped_cz_rads=stripped_cz_rads,
            **kwargs,
        )
        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        json_dict = self._provider._client.compile(request_json)
        return self._provider._map_compile_request_to_client_result(
            json_dict,
            legacy_parser=lambda j_dict: qss.compiler_output.read_json(j_dict, circuits_is_list),
        )

    def target_info(self) -> dict[str, Any]:
        """Retrieves configuration information for this target.

        Returns:
            A dictionary containing various hardware parameters.
        """
        if self._target_info is None:
            self._target_info = self._provider._client.target_info(self.name)["target_info"]

        return self._target_info

    def resource_estimate(
        self, circuits: qiskit.QuantumCircuit | Sequence[qiskit.QuantumCircuit]
    ) -> gss.ResourceEstimate | list[gss.ResourceEstimate]:
        """Generates resource estimates for qiskit circuit(s).

        Args:
            circuits: The circuit(s) used during resource estimation.

        Returns:
            ResourceEstimate(s) containing resource costs (after compilation) for running
            circuit(s) on this backend.
        """
        request_json = self._get_compile_request_json(circuits)
        circuits_is_list = not isinstance(circuits, qiskit.QuantumCircuit)
        json_dict = self._provider._client.resource_estimate(request_json)

        resource_estimates = [
            gss.ResourceEstimate(json_data=resource_estimate)
            for resource_estimate in json_dict["resource_estimates"]
        ]
        if circuits_is_list:
            return resource_estimates
        return resource_estimates[0]

    def submit_aces(
        self,
        qubits: Sequence[int],
        shots: int,
        num_circuits: int,
        mirror_depth: int,
        extra_depth: int,
        *,
        method: str | None = None,
        noise: str | None = None,
        error_prob: float | tuple[float, float, float] | None = None,
        tag: str | None = None,
        lifespan: int | None = None,
        weights: Iterable[int] | None = None,
    ) -> str:
        """Submits the jobs to characterize this target through the ACES protocol.

        The following gate eigenvalues are eestimated. For each qubit in the device, we consider
        six Clifford gates. These are given by the XZ maps: XZ, ZX, -YZ, -XY, ZY, YX. For each of
        these gates, three eigenvalues are returned (X, Y, Z, in that order). Then, the two-qubit
        gate considered here is the CZ in linear connectivity (each qubit n with n + 1). For this
        gate, 15 eigenvalues are considered: XX, XY, XZ, XI, YX, YY, YZ, YI, ZX, ZY, ZZ, ZI, IX, IY
        IZ, in that order.

        If n qubits are characterized, the first 18 * n entries of the list returned by
        `process_aces` will contain the  single-qubit eigenvalues for each gate in the order above.
        After all the single-qubit eigenvalues, the next 15 * (n - 1) entries will contain for the
        CZ connections, in ascending order.

        The protocol in detail can be found in: https://arxiv.org/abs/2108.05803.

        Args:
            qubits: A list with the qubit indices to characterize.
            shots: How many shots to use per circuit submitted.
            num_circuits: How many random circuits to use in the protocol.
            mirror_depth: The half-depth of the mirror portion of the random circuits.
            extra_depth: The depth of the fully random portion of the random circuits.
            method: Which type of method to execute the circuits with.
            noise: Noise model to simulate the protocol with. Valid strings are
                "symmetric_depolarize", "phase_flip", "bit_flip" and "asymmetric_depolarize".
            error_prob: The error probabilities if a string was passed to `noise`.
                * For "asymmetric_depolarize", `error_prob` will be a three-tuple with the error
                rates for the X, Y, Z gates in that order. So, a valid argument would be
                `error_prob = (0.1, 0.1, 0.1)`. Notice that these values must add up to less than
                or equal to 1.
                * For the other channels, `error_prob` is one number less than or equal to 1, e.g.,
                `error_prob = 0.1`.
            tag: Tag for all jobs submitted for this protocol.
            lifespan: How long to store the jobs submitted for in days (only works with right
                permissions).
            weights: Valid Pauli string weights for probes.

        Returns:
            A string with the job id for the ACES job created.

        Raises:
            AssertionError: If the weights are not an Iterable type.
            ValueError: If the target or noise model is not valid.
            ~gss.SuperstaqServerException: If the request fails.
        """
        noise_dict: dict[str, object] = {}
        if noise:
            noise_dict["type"] = noise
            noise_dict["params"] = (
                (error_prob,) if isinstance(error_prob, numbers.Number) else error_prob
            )

        if weights is not None:
            weights = list(weights)
            for weight in weights:
                gss.validation.validate_integer_param(weight, min_val=1)

        return self._provider._client.submit_aces(
            target=self.name,
            qubits=qubits,
            shots=shots,
            num_circuits=num_circuits,
            mirror_depth=mirror_depth,
            extra_depth=extra_depth,
            method=method,
            noise=noise_dict,
            tag=tag,
            lifespan=lifespan,
            weights=weights,
        )

    def process_aces(self, job_id: str) -> list[float]:
        """Process a job submitted through `submit_aces`.

        Args:
            job_id: The job id returned by `submit_aces`.

        Returns:
            The estimated eigenvalues.
        """
        return self._provider._client.process_aces(job_id=job_id)
