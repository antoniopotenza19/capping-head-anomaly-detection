"""Orchestrazione reale: lettura → preprocessing → S1 G → rete → soglia."""

from pathlib import Path

from app.workspace.artifact_checks import verify_pinned_files
from app.workspace.inference_store import read_json


class GuardInferenceAdapter:
    """Compone componenti separati, senza training o ricalibrazione impliciti."""

    def __init__(self, plan: dict, output: Path):
        """Verifica tutte le dipendenze prima di caricare codice o pesi."""
        verify_pinned_files(
            plan["profile"]["pinned"],
            "Dipendenza del modello cambiata: preparare una nuova anteprima.",
        )
        from app.anomaly_detection.autoencoder.ensemble import MaskedEnsemble
        from app.anomaly_detection.data.raw_day import FrozenDayReader

        self.plan, self.output = plan, output
        helper = Path(plan["profile"]["parent_root"]) / "run.py"
        self.reader = FrozenDayReader(plan["profile"]["pinned"], output, helper)
        model_root = Path(plan["profile"]["model_root"])
        self.model = MaskedEnsemble.load(model_root / "branches/G/models/E_R1")
        self.sig1_states = {
            machine["machine"]: read_json(
                model_root / "references" / (machine["machine"] + ".json")
            )
            for machine in plan["machines"]
        }

    def process_day(self, task: dict, machine: dict, states: dict, destination: Path) -> dict:
        """Processa una giornata senza modificare riferimento o soglia."""
        from app.anomaly_detection.data.raw_day import advance_status_states
        from app.anomaly_detection.evaluation.decisions import ScoredDayWriter
        from app.anomaly_detection.preprocessing.day import sig1_providers, transform_day
        from app.anomaly_detection.shift.channel import replace_sig1_channel
        from app.anomaly_detection.shift.history import transform_history

        record, status, full = self.reader.read(task, machine, destination)
        after = advance_status_states(states, status)
        if full is None:
            return self.receipt(0, 0, 0, after, record, status, [])
        # Gli stati precedenti decidono i peer; gli aggiornati valgono da domani.
        excluded = {head for head, active in states.items() if active} | set(machine["left_out"])
        frame = transform_day(full, read_json(Path(machine["reference"])), excluded)
        current = transform_history(
            frame, self.sig1_states[task["machine"]], sig1_providers(frame)
        )
        # The preprocessing frame still carries the original peer-based S1.
        # Keep audit output aligned with G, including windows sent to no model.
        frame["z_Signal1"] = current.sig1_z_g
        finite = frame.scoreable & current.sig1_scoreable
        writer = ScoredDayWriter(destination)
        writer.unscoreable(frame, current, finite)
        scored = frame.loc[finite].copy()
        if not scored.empty:
            # Validate row identity and the finiteness of G before reconstruction.
            scored = replace_sig1_channel(scored, current.loc[finite, "sig1_z_g"])
            scored = writer.score(scored, self.model, machine["threshold"])
        alerts = int(scored.alert.sum()) if not scored.empty else 0
        return self.receipt(len(frame), len(scored), alerts, after, record, status, writer.outputs)

    @staticmethod
    def receipt(rows, scoreable, alerts, after, extraction, status, outputs):
        """Mantiene il contratto usato da ricevute, cursori e frontend."""
        return {
            "rows": rows,
            "scoreable": scoreable,
            "alerts": alerts,
            "states_after": after,
            "extraction": extraction,
            "status": status,
            "outputs": outputs,
        }
