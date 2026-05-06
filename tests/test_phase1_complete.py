"""
APEX — Fase 1: Suite de tests completo
=======================================
Si todos estos tests pasan, el núcleo de comunicación está sólido.
Ejecutar con: pytest tests/test_phase1_complete.py -v --tb=short
"""

import json
import time
import uuid
from datetime import datetime, timedelta

import pytest

from apex.core.enums import (
    AgentRole,
    MessageType,
    ModelTier,
    TaskComplexity,
    TaskStatus,
)
from apex.core.messages import (
    BaseMessage,
    DelegationRequest,
    DependencyBlock,
    Intervention,
    StatusUpdate,
    TaskAssignment,
    TaskResult,
)
from apex.core.protocols import ConversationContext, MessageBus
from apex.utils.model_selector import ModelSelector
from apex.utils.logger import ApexLogger


# ─────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def bus():
    """Bus de mensajes limpio para cada test."""
    return MessageBus()

@pytest.fixture
def conversation_id():
    return str(uuid.uuid4())

@pytest.fixture
def orchestrator_id():
    return "orchestrator-001"

@pytest.fixture
def supervisor_id():
    return "supervisor-001"

@pytest.fixture
def worker_id():
    return "worker-001"

@pytest.fixture
def sample_assignment(orchestrator_id, worker_id, conversation_id):
    return TaskAssignment(
        sender_id=orchestrator_id,
        sender_role=AgentRole.ORCHESTRATOR,
        receiver_id=worker_id,
        task_id=str(uuid.uuid4()),
        description="Analizar el dataset de ventas Q1 2025",
        context={"source": "database", "table": "sales_q1"},
        expected_output="Reporte con métricas clave y anomalías",
        complexity=TaskComplexity.MODERATE,
        requires_supervisor=True,
        conversation_id=conversation_id,
    )


# ─────────────────────────────────────────────
# BLOQUE 1 — ENUMS
# ─────────────────────────────────────────────

class TestEnums:

    def test_all_message_types_exist(self):
        required = [
            "TASK_ASSIGNMENT", "STATUS_UPDATE", "DEPENDENCY_BLOCK",
            "INTERVENTION", "TASK_COMPLETE", "ESCALATE", "HEARTBEAT",
            "RESULT_PARTIAL", "RESULT_FINAL", "REQUEST_HELP", "DELEGATION_REQUEST",
        ]
        for name in required:
            assert hasattr(MessageType, name), f"MessageType.{name} no existe"

    def test_all_agent_roles_exist(self):
        for role in ["ORCHESTRATOR", "SUPERVISOR", "WORKER"]:
            assert hasattr(AgentRole, role), f"AgentRole.{role} no existe"

    def test_all_task_statuses_exist(self):
        required = [
            "PENDING", "IN_PROGRESS", "BLOCKED", "DELEGATED",
            "COMPLETED", "FAILED", "CANCELLED", "WAITING_DEPENDENCY",
        ]
        for name in required:
            assert hasattr(TaskStatus, name), f"TaskStatus.{name} no existe"

    def test_all_complexities_exist(self):
        for name in ["TRIVIAL", "SIMPLE", "MODERATE", "COMPLEX", "CRITICAL"]:
            assert hasattr(TaskComplexity, name)

    def test_all_model_tiers_exist(self):
        for name in ["FAST", "BALANCED", "POWERFUL"]:
            assert hasattr(ModelTier, name)

    def test_enums_are_comparable(self):
        assert AgentRole.ORCHESTRATOR != AgentRole.WORKER
        assert TaskStatus.COMPLETED != TaskStatus.FAILED
        assert TaskComplexity.TRIVIAL != TaskComplexity.CRITICAL

    def test_enums_are_iterable(self):
        roles = list(AgentRole)
        # Phase 1: 3 roles. Phase 10.2 added RED_TEAM (adversarial
        # post-approval reviewer) → 4 roles total.
        assert len(roles) == 4

    def test_enums_have_string_value(self):
        # Los valores deben ser strings legibles, no solo ints
        for role in AgentRole:
            assert isinstance(role.value, str)


# ─────────────────────────────────────────────
# BLOQUE 2 — MENSAJES BASE
# ─────────────────────────────────────────────

class TestBaseMessage:

    def test_auto_generates_id(self, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        assert msg.id is not None
        assert len(msg.id) == 36  # UUID format

    def test_auto_generates_timestamp(self, orchestrator_id, worker_id, conversation_id):
        before = datetime.utcnow()
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        after = datetime.utcnow()
        assert before <= msg.timestamp <= after

    def test_two_messages_have_different_ids(self, orchestrator_id, worker_id, conversation_id):
        kwargs = dict(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        msg1 = BaseMessage(**kwargs)
        msg2 = BaseMessage(**kwargs)
        assert msg1.id != msg2.id

    def test_serialization_to_dict(self, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        d = msg.to_dict()
        assert isinstance(d, dict)
        assert "id" in d
        assert "timestamp" in d
        assert "sender_id" in d
        assert "message_type" in d

    def test_serialization_to_json(self, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        j = msg.to_json()
        assert isinstance(j, str)
        parsed = json.loads(j)
        assert parsed["sender_id"] == orchestrator_id

    def test_deserialization_from_dict(self, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        d = msg.to_dict()
        restored = BaseMessage.from_dict(d)
        assert restored.id == msg.id
        assert restored.sender_id == msg.sender_id

    def test_missing_required_fields_raises(self):
        with pytest.raises(Exception):  # Pydantic ValidationError
            BaseMessage(sender_id="x")  # faltan campos requeridos

    def test_metadata_defaults_to_empty_dict(self, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        assert msg.metadata == {}


# ─────────────────────────────────────────────
# BLOQUE 3 — TIPOS DE MENSAJES ESPECÍFICOS
# ─────────────────────────────────────────────

class TestTaskAssignment:

    def test_creates_correctly(self, sample_assignment):
        assert sample_assignment.complexity == TaskComplexity.MODERATE
        assert sample_assignment.requires_supervisor is True
        assert sample_assignment.message_type == MessageType.TASK_ASSIGNMENT

    def test_message_type_is_set_automatically(self, orchestrator_id, worker_id, conversation_id):
        ta = TaskAssignment(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            task_id=str(uuid.uuid4()),
            description="Test task",
            context={},
            expected_output="Resultado",
            complexity=TaskComplexity.SIMPLE,
            conversation_id=conversation_id,
        )
        assert ta.message_type == MessageType.TASK_ASSIGNMENT

    def test_parent_task_id_is_optional(self, orchestrator_id, worker_id, conversation_id):
        ta = TaskAssignment(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            task_id=str(uuid.uuid4()),
            description="Root task",
            context={},
            expected_output="Output",
            complexity=TaskComplexity.SIMPLE,
            conversation_id=conversation_id,
        )
        assert ta.parent_task_id is None

    def test_context_accepts_nested_dict(self, orchestrator_id, worker_id, conversation_id):
        ta = TaskAssignment(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            task_id=str(uuid.uuid4()),
            description="Task with context",
            context={"db": {"host": "localhost", "port": 5432}},
            expected_output="Output",
            complexity=TaskComplexity.MODERATE,
            conversation_id=conversation_id,
        )
        assert ta.context["db"]["port"] == 5432


class TestStatusUpdate:

    def test_creates_correctly(self, worker_id, supervisor_id, conversation_id):
        su = StatusUpdate(
            sender_id=worker_id,
            sender_role=AgentRole.WORKER,
            receiver_id=supervisor_id,
            task_id=str(uuid.uuid4()),
            status=TaskStatus.IN_PROGRESS,
            progress_pct=45,
            notes="Procesando registros",
            blockers=[],
            conversation_id=conversation_id,
        )
        assert su.progress_pct == 45
        assert su.message_type == MessageType.STATUS_UPDATE

    def test_progress_pct_range(self, worker_id, supervisor_id, conversation_id):
        # 0 y 100 deben ser válidos
        for pct in [0, 50, 100]:
            su = StatusUpdate(
                sender_id=worker_id,
                sender_role=AgentRole.WORKER,
                receiver_id=supervisor_id,
                task_id=str(uuid.uuid4()),
                status=TaskStatus.IN_PROGRESS,
                progress_pct=pct,
                notes="",
                blockers=[],
                conversation_id=conversation_id,
            )
            assert su.progress_pct == pct

    def test_progress_pct_invalid_raises(self, worker_id, supervisor_id, conversation_id):
        with pytest.raises(Exception):
            StatusUpdate(
                sender_id=worker_id,
                sender_role=AgentRole.WORKER,
                receiver_id=supervisor_id,
                task_id=str(uuid.uuid4()),
                status=TaskStatus.IN_PROGRESS,
                progress_pct=150,  # inválido
                notes="",
                blockers=[],
                conversation_id=conversation_id,
            )


class TestDependencyBlock:

    def test_creates_correctly(self, worker_id, supervisor_id, conversation_id):
        db = DependencyBlock(
            sender_id=worker_id,
            sender_role=AgentRole.WORKER,
            receiver_id=supervisor_id,
            task_id=str(uuid.uuid4()),
            waiting_for=["task-abc", "task-xyz"],
            reason="Necesito el dataset procesado",
            can_proceed_partial=False,
            conversation_id=conversation_id,
        )
        assert len(db.waiting_for) == 2
        assert db.message_type == MessageType.DEPENDENCY_BLOCK

    def test_can_proceed_partial_defaults_false(self, worker_id, supervisor_id, conversation_id):
        db = DependencyBlock(
            sender_id=worker_id,
            sender_role=AgentRole.WORKER,
            receiver_id=supervisor_id,
            task_id=str(uuid.uuid4()),
            waiting_for=["task-001"],
            reason="Esperando datos",
            conversation_id=conversation_id,
        )
        assert db.can_proceed_partial is False


class TestIntervention:

    def test_redirect_intervention(self, supervisor_id, worker_id, conversation_id):
        iv = Intervention(
            sender_id=supervisor_id,
            sender_role=AgentRole.SUPERVISOR,
            receiver_id=worker_id,
            task_id=str(uuid.uuid4()),
            intervention_type="REDIRECT",
            new_instructions="Enfócate solo en los últimos 30 días",
            urgency="HIGH",
            conversation_id=conversation_id,
        )
        assert iv.intervention_type == "REDIRECT"
        assert iv.message_type == MessageType.INTERVENTION

    def test_valid_intervention_types(self, supervisor_id, worker_id, conversation_id):
        for itype in ["REDIRECT", "ASSIST", "CANCEL", "ESCALATE"]:
            iv = Intervention(
                sender_id=supervisor_id,
                sender_role=AgentRole.SUPERVISOR,
                receiver_id=worker_id,
                task_id=str(uuid.uuid4()),
                intervention_type=itype,
                new_instructions="instrucciones",
                urgency="NORMAL",
                conversation_id=conversation_id,
            )
            assert iv.intervention_type == itype


class TestTaskResult:

    def test_creates_correctly(self, worker_id, supervisor_id, conversation_id):
        tr = TaskResult(
            sender_id=worker_id,
            sender_role=AgentRole.WORKER,
            receiver_id=supervisor_id,
            task_id=str(uuid.uuid4()),
            status=TaskStatus.COMPLETED,
            output={"summary": "Todo OK", "records": 1500},
            quality_score=0.92,
            lessons_learned="Dataset tenía nulls en columna revenue",
            sub_results=[],
            conversation_id=conversation_id,
        )
        assert tr.quality_score == 0.92
        assert tr.message_type == MessageType.RESULT_FINAL

    def test_quality_score_range(self, worker_id, supervisor_id, conversation_id):
        with pytest.raises(Exception):
            TaskResult(
                sender_id=worker_id,
                sender_role=AgentRole.WORKER,
                receiver_id=supervisor_id,
                task_id=str(uuid.uuid4()),
                status=TaskStatus.COMPLETED,
                output={},
                quality_score=1.5,  # inválido, máx 1.0
                lessons_learned="",
                sub_results=[],
                conversation_id=conversation_id,
            )


class TestDelegationRequest:

    def test_creates_correctly(self, orchestrator_id, conversation_id):
        dr = DelegationRequest(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id="system",
            parent_task_id=str(uuid.uuid4()),
            subtasks=[
                {"description": "Subtarea A", "complexity": "SIMPLE"},
                {"description": "Subtarea B", "complexity": "MODERATE"},
            ],
            needs_supervisor=True,
            parallelizable=True,
            conversation_id=conversation_id,
        )
        assert len(dr.subtasks) == 2
        assert dr.parallelizable is True
        assert dr.message_type == MessageType.DELEGATION_REQUEST


# ─────────────────────────────────────────────
# BLOQUE 4 — MESSAGE BUS
# ─────────────────────────────────────────────

class TestMessageBus:

    def test_send_and_receive(self, bus, orchestrator_id, worker_id, conversation_id):
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        bus.send(msg)
        messages = bus.get_messages(worker_id)
        assert len(messages) == 1
        assert messages[0].id == msg.id

    def test_messages_are_isolated_per_agent(self, bus, orchestrator_id, conversation_id):
        msg_to_worker = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id="worker-A",
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        bus.send(msg_to_worker)
        # worker-B no debe ver mensajes de worker-A
        assert bus.get_messages("worker-B") == []

    def test_subscribe_callback_called(self, bus, orchestrator_id, conversation_id):
        received = []

        def callback(msg):
            received.append(msg)

        bus.subscribe("agent-X", callback)
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id="agent-X",
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        bus.send(msg)
        assert len(received) == 1

    def test_broadcast_reaches_all_roles(self, bus, conversation_id):
        bus.register_agent("sup-1", AgentRole.SUPERVISOR)
        bus.register_agent("sup-2", AgentRole.SUPERVISOR)
        bus.register_agent("wrk-1", AgentRole.WORKER)

        msg = BaseMessage(
            sender_id="orchestrator-001",
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id="broadcast",
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        bus.broadcast(msg, roles=[AgentRole.SUPERVISOR])

        assert len(bus.get_messages("sup-1")) == 1
        assert len(bus.get_messages("sup-2")) == 1
        assert len(bus.get_messages("wrk-1")) == 0  # workers no reciben

    def test_conversation_history(self, bus, orchestrator_id, worker_id, conversation_id):
        for _ in range(3):
            msg = BaseMessage(
                sender_id=orchestrator_id,
                sender_role=AgentRole.ORCHESTRATOR,
                receiver_id=worker_id,
                message_type=MessageType.HEARTBEAT,
                conversation_id=conversation_id,
            )
            bus.send(msg)

        history = bus.get_conversation_history(conversation_id)
        assert len(history) == 3

    def test_different_conversations_are_isolated(self, bus, orchestrator_id, worker_id):
        conv_a = str(uuid.uuid4())
        conv_b = str(uuid.uuid4())

        for conv in [conv_a, conv_b]:
            bus.send(BaseMessage(
                sender_id=orchestrator_id,
                sender_role=AgentRole.ORCHESTRATOR,
                receiver_id=worker_id,
                message_type=MessageType.HEARTBEAT,
                conversation_id=conv,
            ))

        assert len(bus.get_conversation_history(conv_a)) == 1
        assert len(bus.get_conversation_history(conv_b)) == 1

    def test_get_messages_clears_queue(self, bus, orchestrator_id, worker_id, conversation_id):
        bus.send(BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        ))
        bus.get_messages(worker_id)  # primera lectura
        second_read = bus.get_messages(worker_id)  # segunda lectura
        assert second_read == []  # la cola debe estar vacía

    def test_message_ordering(self, bus, orchestrator_id, worker_id, conversation_id):
        """Los mensajes deben llegar en orden FIFO."""
        ids = []
        for i in range(5):
            msg = BaseMessage(
                sender_id=orchestrator_id,
                sender_role=AgentRole.ORCHESTRATOR,
                receiver_id=worker_id,
                message_type=MessageType.HEARTBEAT,
                conversation_id=conversation_id,
                metadata={"order": i},
            )
            bus.send(msg)
            ids.append(msg.id)

        received = bus.get_messages(worker_id)
        received_ids = [m.id for m in received]
        assert received_ids == ids


# ─────────────────────────────────────────────
# BLOQUE 5 — CONVERSATION CONTEXT
# ─────────────────────────────────────────────

class TestConversationContext:

    def test_tracks_messages(self, conversation_id, orchestrator_id, worker_id):
        ctx = ConversationContext(conversation_id=conversation_id)
        msg = BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        )
        ctx.add_message(msg)
        assert len(ctx.messages) == 1

    def test_get_messages_by_type(self, conversation_id, orchestrator_id, worker_id):
        ctx = ConversationContext(conversation_id=conversation_id)
        for mtype in [MessageType.HEARTBEAT, MessageType.STATUS_UPDATE, MessageType.HEARTBEAT]:
            msg = BaseMessage(
                sender_id=orchestrator_id,
                sender_role=AgentRole.ORCHESTRATOR,
                receiver_id=worker_id,
                message_type=mtype,
                conversation_id=conversation_id,
            )
            ctx.add_message(msg)

        heartbeats = ctx.get_by_type(MessageType.HEARTBEAT)
        assert len(heartbeats) == 2

    def test_get_messages_by_sender(self, conversation_id, worker_id):
        ctx = ConversationContext(conversation_id=conversation_id)
        for sender in ["agent-A", "agent-A", "agent-B"]:
            msg = BaseMessage(
                sender_id=sender,
                sender_role=AgentRole.WORKER,
                receiver_id=worker_id,
                message_type=MessageType.HEARTBEAT,
                conversation_id=conversation_id,
            )
            ctx.add_message(msg)

        from_a = ctx.get_by_sender("agent-A")
        assert len(from_a) == 2

    def test_summary_dict(self, conversation_id, orchestrator_id, worker_id):
        ctx = ConversationContext(conversation_id=conversation_id)
        ctx.add_message(BaseMessage(
            sender_id=orchestrator_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=worker_id,
            message_type=MessageType.HEARTBEAT,
            conversation_id=conversation_id,
        ))
        summary = ctx.summary()
        assert "conversation_id" in summary
        assert "total_messages" in summary
        assert summary["total_messages"] == 1


# ─────────────────────────────────────────────
# BLOQUE 6 — MODEL SELECTOR
# ─────────────────────────────────────────────

class TestModelSelector:

    def test_complexity_maps_to_correct_tier_default(self, monkeypatch):
        from apex.utils.model_selector import (
            DEFAULT_MODEL_BALANCED,
            DEFAULT_MODEL_FAST,
            DEFAULT_MODEL_POWERFUL,
        )

        for var in (
            "APEX_MODEL",
            "APEX_OPENAI_MODEL",
            "APEX_OPENAI_MODEL_FAST",
            "APEX_OPENAI_MODEL_BALANCED",
            "APEX_OPENAI_MODEL_POWERFUL",
        ):
            monkeypatch.delenv(var, raising=False)

        assert ModelSelector.select_model(TaskComplexity.TRIVIAL) == DEFAULT_MODEL_FAST
        assert ModelSelector.select_model(TaskComplexity.SIMPLE) == DEFAULT_MODEL_FAST
        assert ModelSelector.select_model(TaskComplexity.MODERATE) == DEFAULT_MODEL_BALANCED
        assert ModelSelector.select_model(TaskComplexity.COMPLEX) == DEFAULT_MODEL_POWERFUL
        assert ModelSelector.select_model(TaskComplexity.CRITICAL) == DEFAULT_MODEL_POWERFUL

    def test_override_ignores_complexity(self):
        override = "custom-model"
        model = ModelSelector.select_model(TaskComplexity.CRITICAL, override=override)
        assert model == override

    def test_returns_non_empty_string(self):
        for complexity in TaskComplexity:
            model = ModelSelector.select_model(complexity)
            assert isinstance(model, str)
            assert model

    def test_apex_model_env_overrides_default(self, monkeypatch):
        """``APEX_MODEL`` is the universal override regardless of backend."""
        monkeypatch.setenv("APEX_MODEL", "pinned-model")
        for complexity in TaskComplexity:
            assert ModelSelector.select_model(complexity) == "pinned-model"

    def test_estimate_complexity_short_task(self):
        complexity = ModelSelector.estimate_complexity("Di hola")
        assert complexity in [TaskComplexity.TRIVIAL, TaskComplexity.SIMPLE]

    def test_estimate_complexity_long_task(self):
        description = (
            "Analiza el comportamiento de los usuarios en los últimos 6 meses, "
            "identifica patrones de churn, cruza con datos de soporte, "
            "genera predicciones con intervalos de confianza y propón "
            "estrategias de retención segmentadas por cohort."
        )
        complexity = ModelSelector.estimate_complexity(description)
        assert complexity in [TaskComplexity.COMPLEX, TaskComplexity.CRITICAL]

    def test_estimate_complexity_is_deterministic(self):
        desc = "Resumir este texto en 3 puntos"
        assert ModelSelector.estimate_complexity(desc) == ModelSelector.estimate_complexity(desc)

    def test_model_tier_mapping(self):
        assert ModelSelector.tier_for(TaskComplexity.TRIVIAL) == ModelTier.FAST
        assert ModelSelector.tier_for(TaskComplexity.MODERATE) == ModelTier.BALANCED
        assert ModelSelector.tier_for(TaskComplexity.CRITICAL) == ModelTier.POWERFUL


# ─────────────────────────────────────────────
# BLOQUE 7 — FLUJOS COMPLETOS (integración)
# ─────────────────────────────────────────────

class TestCompleteFlows:

    def test_task_assignment_flow(self, bus, conversation_id):
        """
        Flujo completo: Orquestador asigna → Worker recibe →
        Worker actualiza estado → Supervisor recibe update
        """
        orch_id = "orch-001"
        sup_id = "sup-001"
        wrk_id = "wrk-001"
        task_id = str(uuid.uuid4())

        bus.register_agent(sup_id, AgentRole.SUPERVISOR)
        bus.register_agent(wrk_id, AgentRole.WORKER)

        # 1. Orquestador asigna tarea al worker
        assignment = TaskAssignment(
            sender_id=orch_id,
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=wrk_id,
            task_id=task_id,
            description="Procesar archivo CSV",
            context={"file": "data.csv"},
            expected_output="Estadísticas descriptivas",
            complexity=TaskComplexity.SIMPLE,
            conversation_id=conversation_id,
        )
        bus.send(assignment)

        # 2. Worker recibe la tarea
        worker_inbox = bus.get_messages(wrk_id)
        assert len(worker_inbox) == 1
        assert worker_inbox[0].message_type == MessageType.TASK_ASSIGNMENT

        # 3. Worker manda update de progreso al supervisor
        update = StatusUpdate(
            sender_id=wrk_id,
            sender_role=AgentRole.WORKER,
            receiver_id=sup_id,
            task_id=task_id,
            status=TaskStatus.IN_PROGRESS,
            progress_pct=50,
            notes="Procesando filas",
            blockers=[],
            conversation_id=conversation_id,
        )
        bus.send(update)

        # 4. Supervisor recibe el update
        sup_inbox = bus.get_messages(sup_id)
        assert len(sup_inbox) == 1
        assert sup_inbox[0].message_type == MessageType.STATUS_UPDATE

        # 5. Historial de conversación tiene ambos mensajes
        history = bus.get_conversation_history(conversation_id)
        assert len(history) == 2

    def test_dependency_block_flow(self, bus, conversation_id):
        """Worker se bloquea → Supervisor recibe → Supervisor interviene."""
        sup_id = "sup-002"
        wrk_id = "wrk-002"
        task_id = str(uuid.uuid4())

        bus.register_agent(sup_id, AgentRole.SUPERVISOR)
        bus.register_agent(wrk_id, AgentRole.WORKER)

        # Worker se bloquea
        block = DependencyBlock(
            sender_id=wrk_id,
            sender_role=AgentRole.WORKER,
            receiver_id=sup_id,
            task_id=task_id,
            waiting_for=["task-upstream-001"],
            reason="Necesito el modelo entrenado primero",
            can_proceed_partial=False,
            conversation_id=conversation_id,
        )
        bus.send(block)

        # Supervisor ve el bloqueo
        sup_inbox = bus.get_messages(sup_id)
        assert sup_inbox[0].message_type == MessageType.DEPENDENCY_BLOCK

        # Supervisor interviene
        intervention = Intervention(
            sender_id=sup_id,
            sender_role=AgentRole.SUPERVISOR,
            receiver_id=wrk_id,
            task_id=task_id,
            intervention_type="ASSIST",
            new_instructions="Usa el modelo de la semana pasada mientras esperas",
            urgency="NORMAL",
            conversation_id=conversation_id,
        )
        bus.send(intervention)

        # Worker recibe intervención
        wrk_inbox = bus.get_messages(wrk_id)
        assert wrk_inbox[0].message_type == MessageType.INTERVENTION

    def test_full_task_lifecycle(self, bus, conversation_id):
        """Ciclo completo: asignación → progreso → resultado."""
        sup_id = "sup-003"
        wrk_id = "wrk-003"
        task_id = str(uuid.uuid4())

        bus.register_agent(sup_id, AgentRole.SUPERVISOR)
        bus.register_agent(wrk_id, AgentRole.WORKER)

        # Asignación
        bus.send(TaskAssignment(
            sender_id="orch-001",
            sender_role=AgentRole.ORCHESTRATOR,
            receiver_id=wrk_id,
            task_id=task_id,
            description="Tarea completa de prueba",
            context={},
            expected_output="Algo útil",
            complexity=TaskComplexity.MODERATE,
            conversation_id=conversation_id,
        ))

        bus.get_messages(wrk_id)  # Worker lee

        # Progreso intermedio
        bus.send(StatusUpdate(
            sender_id=wrk_id,
            sender_role=AgentRole.WORKER,
            receiver_id=sup_id,
            task_id=task_id,
            status=TaskStatus.IN_PROGRESS,
            progress_pct=75,
            notes="Casi listo",
            blockers=[],
            conversation_id=conversation_id,
        ))

        # Resultado final
        bus.send(TaskResult(
            sender_id=wrk_id,
            sender_role=AgentRole.WORKER,
            receiver_id=sup_id,
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            output={"result": "Tarea completada exitosamente"},
            quality_score=0.95,
            lessons_learned="Sin novedades",
            sub_results=[],
            conversation_id=conversation_id,
        ))

        sup_inbox = bus.get_messages(sup_id)
        types = [m.message_type for m in sup_inbox]
        assert MessageType.STATUS_UPDATE in types
        assert MessageType.RESULT_FINAL in types

        history = bus.get_conversation_history(conversation_id)
        assert len(history) == 3


# ─────────────────────────────────────────────
# BLOQUE 8 — RENDIMIENTO BÁSICO
# ─────────────────────────────────────────────

class TestPerformance:

    def test_bus_handles_1000_messages(self, bus, conversation_id):
        """El bus no debe degradarse con volumen."""
        start = time.time()
        for i in range(1000):
            bus.send(BaseMessage(
                sender_id="sender",
                sender_role=AgentRole.WORKER,
                receiver_id="receiver",
                message_type=MessageType.HEARTBEAT,
                conversation_id=conversation_id,
            ))
        elapsed = time.time() - start
        assert elapsed < 2.0, f"1000 mensajes tardaron {elapsed:.2f}s, demasiado lento"

    def test_message_creation_is_fast(self):
        """Crear 500 mensajes debe ser rápido."""
        start = time.time()
        for _ in range(500):
            TaskAssignment(
                sender_id="orch",
                sender_role=AgentRole.ORCHESTRATOR,
                receiver_id="wrk",
                task_id=str(uuid.uuid4()),
                description="Task",
                context={},
                expected_output="Output",
                complexity=TaskComplexity.SIMPLE,
                conversation_id=str(uuid.uuid4()),
            )
        elapsed = time.time() - start
        assert elapsed < 1.0
