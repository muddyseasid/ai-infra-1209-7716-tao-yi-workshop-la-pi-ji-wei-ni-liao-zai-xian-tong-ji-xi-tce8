"""End-to-end orchestration pipeline across all 8 pottery wheel ranking subpackages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pottery_wheel_rank.bodyclay_div_mixer import diversify_wheel_slots
from pottery_wheel_rank.clay_welford_norm import ClayNormConfig, normalize_batch
from pottery_wheel_rank.clay_welford_norm.service import build_seed_norm_stats
from pottery_wheel_rank.kiln_service_rerank import rerank_excluding_kiln_outages
from pottery_wheel_rank.potter_ctx_prep import prepare_station_context
from pottery_wheel_rank.pottery_rank_ledger import (
    export_ledger_snapshot,
    persist_ranking_receipt,
    summarize_ledger_history,
)
from pottery_wheel_rank.studio_policy_vault import (
    ensure_seed_policy,
    get_active_policy,
    publish_studio_policy,
)
from pottery_wheel_rank.studio_store import StudioSQLiteStore
from pottery_wheel_rank.wheel_eval_suite import EvalQueryCase, evaluate_ranking_suite
from pottery_wheel_rank.wheel_fit_ranker import rank_normalized_stations


def load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class StudioRankingPipeline:
    """Coordinated ranking pipeline backed by SQLite WAL policy and audit storage."""

    def __init__(
        self,
        store: StudioSQLiteStore,
        policy_config: dict[str, Any],
        seed_config: dict[str, Any],
    ) -> None:
        self.store = store
        self.policy_config = dict(policy_config)
        self.seed_config = dict(seed_config)
        self.norm_stats = build_seed_norm_stats(self.seed_config)
        self.norm_cfg = ClayNormConfig(
            eps=float(self.seed_config.get("norm_eps", 1e-8)),
            freeze_reference_stats=True,
        )
        self.ood_centroid = tuple(float(v) for v in self.seed_config.get("ood_centroid", [0.0] * 6))
        self.max_mahalanobis_sq = float(self.seed_config.get("max_mahalanobis_sq", 18.0))
        ensure_seed_policy(self.store, self.policy_config)

    def active_policy(self) -> dict[str, Any]:
        policy_id = str(self.policy_config.get("policy_id", "studio-default"))
        return get_active_policy(self.store, policy_id).to_dict()

    def publish_policy(self, raw_policy: dict[str, Any]) -> dict[str, Any]:
        receipt = publish_studio_policy(self.store, raw_policy)
        return receipt.to_dict()

    def run_ranking_cycle(
        self,
        request_payload: dict[str, Any],
        persist: bool = True,
        freeze_norm_stats: bool = True,
    ) -> dict[str, Any]:
        policy_id = str(self.policy_config.get("policy_id", "studio-default"))
        policy = get_active_policy(self.store, policy_id)

        prep = prepare_station_context(request_payload)
        norm_cfg = ClayNormConfig(
            eps=self.norm_cfg.eps,
            freeze_reference_stats=freeze_norm_stats,
        )
        ref_stats = self.norm_stats if freeze_norm_stats else None
        norm = normalize_batch(
            request_id=prep.request_id,
            rows=prep.valid_rows,
            reference_stats=ref_stats,
            config=norm_cfg,
        )
        ranked = rank_normalized_stations(
            request_id=prep.request_id,
            rows=norm.rows,
            policy=policy,
            store=self.store,
            ood_centroid=self.ood_centroid,
            max_mahalanobis_sq=self.max_mahalanobis_sq,
        )
        mixed = diversify_wheel_slots(
            request_id=prep.request_id,
            candidates=ranked.candidates,
            quota_weights=policy.clay_quota_weights,
            target_slots=prep.target_slots,
            sliding_window_size=policy.sliding_window_size,
            diversity_penalty=policy.diversity_penalty,
            config_hash=policy.config_hash,
        )
        reranked = rerank_excluding_kiln_outages(
            request_id=prep.request_id,
            slots=mixed.slots,
            booking_epoch=prep.booking_epoch,
            booking_end_epoch=prep.booking_end_epoch,
            policy=policy,
            store=self.store,
        )

        ledger_receipt = None
        if persist:
            ledger_receipt = persist_ranking_receipt(
                store=self.store,
                rerank_result=reranked,
                quota_allocation=mixed.quota_allocation,
                policy_id=policy.policy_id,
            ).to_dict()

        rel_grades = {
            str(k): float(v)
            for k, v in (request_payload.get("relevance_grades") or {}).items()
        }
        eval_case = EvalQueryCase(
            query_id=prep.request_id,
            ranked_wheel_ids=tuple(s.wheel_id for s in reranked.ranked_slots),
            ranked_clay_bodies=tuple(s.clay_body for s in reranked.ranked_slots),
            relevance_grades=rel_grades,
        )
        eval_report = evaluate_ranking_suite(
            [eval_case],
            k=int(self.seed_config.get("eval_k", 5)),
        )

        return {
            "policy": policy.to_dict(),
            "prep": prep.to_dict(),
            "norm": norm.to_dict(),
            "ranker": ranked.to_dict(),
            "diversity": mixed.to_dict(),
            "rerank": reranked.to_dict(),
            "ledger_receipt": ledger_receipt,
            "eval": eval_report.to_dict(),
        }

    def export_ledger(self, output_path: str | Path) -> dict[str, Any]:
        return export_ledger_snapshot(self.store, output_path).to_dict()

    def ledger_summary(self) -> dict[str, Any]:
        return summarize_ledger_history(self.store).to_dict()
