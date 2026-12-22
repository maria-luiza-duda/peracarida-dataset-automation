#!/usr/bin/env python3
"""DataLoader reutilizável para leitura e filtragem de ``peracarida_vlm_3d_ready.jsonl``.

Fornece a dataclass :class:`PeracaridaSample`, a classe :class:`PeracaridaVLMDataset`
(compatível com iteração, indexação e encadeamento de filtros) e a função auxiliar
:func:`load_vlm_dataset`.

Exemplo de uso em Python::

    from dataloader_vlm import PeracaridaVLMDataset, load_vlm_dataset

    dataset = load_vlm_dataset(
        "peracarida_vlm_3d_ready.jsonl",
        orders=["Cumacea", "Amphipoda"],
        require_lateral_body=True,
        require_dorsal_body=True,
        safe_only=True,
    )
    print(len(dataset), dataset.summary())
    for sample in dataset:
        print(sample.species_name, sample.lateral_views, sample.dorsal_views)

Exemplo via CLI::

    python dataloader_vlm.py peracarida_vlm_3d_ready.jsonl --order Cumacea --lateral-body --dorsal-body --safe-only
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union, overload

VALID_ORDERS: Tuple[str, ...] = (
    "Amphipoda",
    "Cumacea",
    "Isopoda",
    "Mysida",
    "Tanaidacea",
    "Other",
)

SAFE_PROVENANCE_FLAG = "SAFE_SINGLE_TYPE"
MIX_PROVENANCE_FLAG = "CHECK_SPECIMEN_MIX"

_LATERAL_LABEL_TOKENS = ("lateral_body", "carapace_lateral")
_DORSAL_LABEL_TOKENS = ("dorsal_body", "carapace_dorsal")


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _clean_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return None if math.isnan(num) else num
    text = _clean_str(value)
    if not text:
        return None
    try:
        num = float(text.replace(",", "."))
        return None if math.isnan(num) else num
    except ValueError:
        return None


def _split_semicolon_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [_clean_str(item) for item in value if _clean_str(item)]
    text = _clean_str(value)
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _normalize_str_set(values: Optional[Union[str, Iterable[str]]]) -> Optional[set[str]]:
    if values is None:
        return None
    if isinstance(values, str):
        items = [v.strip() for v in values.split(",") if v.strip()]
    else:
        items = [str(v).strip() for v in values if str(v).strip()]
    return {item.lower() for item in items} if items else None


def _has_specific_view(views: Sequence[str], target_token: str, family_tokens: Tuple[str, ...]) -> bool:
    if not views:
        return False
    lowered = [v.lower() for v in views]
    if any(target_token in v for v in lowered):
        return True
    # Se nenhum caminho carrega rótulo explícito da família (ex.: nomes sintéticos em testes),
    # assume-se que a lista daquela orientação representa a vista corporal correspondente.
    has_any_family_label = any(
        any(tok in v for tok in family_tokens) for v in lowered
    )
    return not has_any_family_label


@dataclass(frozen=True)
class PeracaridaSample:
    """Representação tipada de um registro multimodal do arquivo JSONL."""

    species_id: str
    pdf_sha256: str = ""
    quality_tier: str = ""
    order_corrected: str = ""
    species_name: str = ""
    body_length_mm: Optional[float] = None
    provenance_guard_status: str = ""
    specimen_provenance_text: str = "unspecified"
    specimen_provenance: List[str] = field(default_factory=list)
    lateral_views: List[str] = field(default_factory=list)
    dorsal_views: List[str] = field(default_factory=list)
    scale_bar_crops: List[str] = field(default_factory=list)
    geometric_cues_3d: List[str] = field(default_factory=list)
    diagnosis_habitus: str = ""
    carapace_cephalon: str = ""
    thorax_pereon: str = ""
    abdomen_pleon_telson: str = ""
    notes: str = ""

    @classmethod
    def from_dict(
        cls,
        raw: Dict[str, Any],
        image_root: Optional[Union[str, Path]] = None,
    ) -> "PeracaridaSample":
        """Constrói um :class:`PeracaridaSample` a partir de um dicionário JSONL."""
        lateral = _split_semicolon_list(raw.get("lateral_views"))
        dorsal = _split_semicolon_list(raw.get("dorsal_views"))
        scale_bars = _split_semicolon_list(raw.get("scale_bar_crops"))

        if image_root is not None:
            root = Path(image_root)
            lateral = [str(root / Path(p).name) for p in lateral]
            dorsal = [str(root / Path(p).name) for p in dorsal]
            scale_bars = [str(root / Path(p).name) for p in scale_bars]

        return cls(
            species_id=_clean_str(raw.get("species_id")),
            pdf_sha256=_clean_str(raw.get("pdf_sha256")),
            quality_tier=_clean_str(raw.get("quality_tier")),
            order_corrected=_clean_str(raw.get("order_corrected")),
            species_name=_clean_str(raw.get("species_name")),
            body_length_mm=_clean_float(raw.get("body_length_mm")),
            provenance_guard_status=_clean_str(raw.get("provenance_guard_status")),
            specimen_provenance_text=_clean_str(raw.get("specimen_provenance_text")) or "unspecified",
            specimen_provenance=_split_semicolon_list(raw.get("specimen_provenance")),
            lateral_views=lateral,
            dorsal_views=dorsal,
            scale_bar_crops=scale_bars,
            geometric_cues_3d=_split_semicolon_list(raw.get("geometric_cues_3d")),
            diagnosis_habitus=_clean_str(raw.get("diagnosis_habitus")),
            carapace_cephalon=_clean_str(raw.get("carapace_cephalon")),
            thorax_pereon=_clean_str(raw.get("thorax_pereon")),
            abdomen_pleon_telson=_clean_str(raw.get("abdomen_pleon_telson")),
            notes=_clean_str(raw.get("notes") or raw.get("notes_multimodal_or_editorial")),
        )

    @property
    def is_safe_single_type(self) -> bool:
        """Retorna ``True`` quando ``provenance_guard_status == 'SAFE_SINGLE_TYPE'``."""
        return self.provenance_guard_status.upper() == SAFE_PROVENANCE_FLAG

    @property
    def has_lateral(self) -> bool:
        """Retorna ``True`` se houver qualquer vista lateral (corpo inteiro ou carapaça)."""
        return bool(self.lateral_views)

    @property
    def has_dorsal(self) -> bool:
        """Retorna ``True`` se houver qualquer vista dorsal (corpo inteiro ou carapaça)."""
        return bool(self.dorsal_views)

    @property
    def has_lateral_body(self) -> bool:
        """Retorna ``True`` se houver recorte de vista ``lateral_body``."""
        return _has_specific_view(self.lateral_views, "lateral_body", _LATERAL_LABEL_TOKENS)

    @property
    def has_dorsal_body(self) -> bool:
        """Retorna ``True`` se houver recorte de vista ``dorsal_body``."""
        return _has_specific_view(self.dorsal_views, "dorsal_body", _DORSAL_LABEL_TOKENS)

    @property
    def has_scale_bar(self) -> bool:
        """Retorna ``True`` se houver recorte de barra de escala."""
        return bool(self.scale_bar_crops)

    def has_view(self, view_name: str) -> bool:
        """Verifica se o registro possui a vista solicitada.

        Valores aceitos: ``lateral_body``, ``dorsal_body``, ``carapace_lateral``,
        ``carapace_dorsal``, ``lateral``, ``dorsal`` e ``scale_bar``.
        """
        key = view_name.strip().lower()
        if key == "lateral_body":
            return self.has_lateral_body
        if key == "dorsal_body":
            return self.has_dorsal_body
        if key == "carapace_lateral":
            return any("carapace_lateral" in v.lower() for v in self.lateral_views)
        if key == "carapace_dorsal":
            return any("carapace_dorsal" in v.lower() for v in self.dorsal_views)
        if key == "lateral":
            return self.has_lateral
        if key == "dorsal":
            return self.has_dorsal
        if key == "scale_bar":
            return self.has_scale_bar
        raise ValueError(
            f"Vista desconhecida '{view_name}'. Use uma de: "
            "lateral_body, dorsal_body, carapace_lateral, carapace_dorsal, lateral, dorsal, scale_bar."
        )

    def to_dict(self) -> Dict[str, Any]:
        """Converte o registro de volta para um dicionário Python limpo."""
        return {
            "species_id": self.species_id,
            "pdf_sha256": self.pdf_sha256,
            "quality_tier": self.quality_tier,
            "order_corrected": self.order_corrected,
            "species_name": self.species_name,
            "body_length_mm": self.body_length_mm,
            "provenance_guard_status": self.provenance_guard_status,
            "specimen_provenance_text": self.specimen_provenance_text,
            "specimen_provenance": list(self.specimen_provenance),
            "lateral_views": list(self.lateral_views),
            "dorsal_views": list(self.dorsal_views),
            "scale_bar_crops": list(self.scale_bar_crops),
            "geometric_cues_3d": list(self.geometric_cues_3d),
            "diagnosis_habitus": self.diagnosis_habitus,
            "carapace_cephalon": self.carapace_cephalon,
            "thorax_pereon": self.thorax_pereon,
            "abdomen_pleon_telson": self.abdomen_pleon_telson,
            "notes": self.notes,
        }


class PeracaridaVLMDataset:
    """Dataset filtrável para leitura de ``peracarida_vlm_3d_ready.jsonl``.

    Compatível com iteração, ``len()``, indexação/fatiamento (inclusive para uso
    com ``torch.utils.data.DataLoader``) e filtragem encadeada via :meth:`filter`.
    """

    def __init__(
        self,
        jsonl_path: Optional[Union[str, Path]] = None,
        *,
        orders: Optional[Union[str, Iterable[str]]] = None,
        require_lateral_body: bool = False,
        require_dorsal_body: bool = False,
        require_lateral: bool = False,
        require_dorsal: bool = False,
        required_views: Optional[Union[str, Iterable[str]]] = None,
        safe_only: bool = False,
        provenance_status: Optional[Union[str, Iterable[str]]] = None,
        image_root: Optional[Union[str, Path]] = None,
        _samples: Optional[Sequence[PeracaridaSample]] = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.image_root = Path(image_root) if image_root is not None else None

        if _samples is not None:
            loaded = list(_samples)
        else:
            if self.jsonl_path is None:
                raise ValueError("Informe 'jsonl_path' para carregar o dataset.")
            loaded = self._read_jsonl(self.jsonl_path, image_root=self.image_root)

        self._samples: List[PeracaridaSample] = self._apply_filters(
            loaded,
            orders=orders,
            require_lateral_body=require_lateral_body,
            require_dorsal_body=require_dorsal_body,
            require_lateral=require_lateral,
            require_dorsal=require_dorsal,
            required_views=required_views,
            safe_only=safe_only,
            provenance_status=provenance_status,
        )

    @staticmethod
    def _read_jsonl(
        jsonl_path: Path,
        image_root: Optional[Path] = None,
    ) -> List[PeracaridaSample]:
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Arquivo JSONL não encontrado: {jsonl_path}")
        samples: List[PeracaridaSample] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSON inválido na linha {line_no} de {jsonl_path}: {exc}"
                    ) from exc
                samples.append(PeracaridaSample.from_dict(raw, image_root=image_root))
        return samples

    @staticmethod
    def _apply_filters(
        samples: Sequence[PeracaridaSample],
        *,
        orders: Optional[Union[str, Iterable[str]]] = None,
        require_lateral_body: bool = False,
        require_dorsal_body: bool = False,
        require_lateral: bool = False,
        require_dorsal: bool = False,
        required_views: Optional[Union[str, Iterable[str]]] = None,
        safe_only: bool = False,
        provenance_status: Optional[Union[str, Iterable[str]]] = None,
    ) -> List[PeracaridaSample]:
        order_set = _normalize_str_set(orders)
        status_set = _normalize_str_set(provenance_status)
        if safe_only:
            status_set = {SAFE_PROVENANCE_FLAG.lower()}

        view_reqs: List[str] = []
        if require_lateral_body:
            view_reqs.append("lateral_body")
        if require_dorsal_body:
            view_reqs.append("dorsal_body")
        if require_lateral:
            view_reqs.append("lateral")
        if require_dorsal:
            view_reqs.append("dorsal")
        extra_views = _normalize_str_set(required_views)
        if extra_views:
            view_reqs.extend(sorted(extra_views))

        filtered: List[PeracaridaSample] = []
        for sample in samples:
            if order_set is not None and sample.order_corrected.lower() not in order_set:
                continue
            if (
                status_set is not None
                and sample.provenance_guard_status.lower() not in status_set
            ):
                continue
            if any(not sample.has_view(v) for v in view_reqs):
                continue
            filtered.append(sample)
        return filtered

    def filter(
        self,
        *,
        orders: Optional[Union[str, Iterable[str]]] = None,
        require_lateral_body: bool = False,
        require_dorsal_body: bool = False,
        require_lateral: bool = False,
        require_dorsal: bool = False,
        required_views: Optional[Union[str, Iterable[str]]] = None,
        safe_only: bool = False,
        provenance_status: Optional[Union[str, Iterable[str]]] = None,
    ) -> "PeracaridaVLMDataset":
        """Retorna um novo :class:`PeracaridaVLMDataset` filtrado sem reler o arquivo."""
        return PeracaridaVLMDataset(
            jsonl_path=self.jsonl_path,
            orders=orders,
            require_lateral_body=require_lateral_body,
            require_dorsal_body=require_dorsal_body,
            require_lateral=require_lateral,
            require_dorsal=require_dorsal,
            required_views=required_views,
            safe_only=safe_only,
            provenance_status=provenance_status,
            image_root=self.image_root,
            _samples=self._samples,
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[PeracaridaSample]:
        return iter(self._samples)

    @overload
    def __getitem__(self, index: int) -> PeracaridaSample: ...

    @overload
    def __getitem__(self, index: slice) -> List[PeracaridaSample]: ...

    def __getitem__(
        self, index: Union[int, slice]
    ) -> Union[PeracaridaSample, List[PeracaridaSample]]:
        return self._samples[index]

    def __repr__(self) -> str:
        src = str(self.jsonl_path) if self.jsonl_path else "<in-memory>"
        return f"PeracaridaVLMDataset(samples={len(self._samples)}, source={src!r})"

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Retorna todos os registros filtrados como lista de dicionários."""
        return [sample.to_dict() for sample in self._samples]

    def summary(self) -> Dict[str, Any]:
        """Retorna um resumo agregado dos registros atualmente carregados."""
        return {
            "total": len(self._samples),
            "by_order": dict(Counter(s.order_corrected or "unspecified" for s in self._samples)),
            "by_provenance_guard": dict(
                Counter(s.provenance_guard_status or "unspecified" for s in self._samples)
            ),
            "with_lateral_body": sum(1 for s in self._samples if s.has_lateral_body),
            "with_dorsal_body": sum(1 for s in self._samples if s.has_dorsal_body),
            "with_lateral_and_dorsal_body": sum(
                1 for s in self._samples if s.has_lateral_body and s.has_dorsal_body
            ),
            "with_any_lateral_and_dorsal": sum(
                1 for s in self._samples if s.has_lateral and s.has_dorsal
            ),
        }


def load_vlm_dataset(
    jsonl_path: Union[str, Path],
    *,
    orders: Optional[Union[str, Iterable[str]]] = None,
    require_lateral_body: bool = False,
    require_dorsal_body: bool = False,
    require_lateral: bool = False,
    require_dorsal: bool = False,
    required_views: Optional[Union[str, Iterable[str]]] = None,
    safe_only: bool = False,
    provenance_status: Optional[Union[str, Iterable[str]]] = None,
    image_root: Optional[Union[str, Path]] = None,
) -> PeracaridaVLMDataset:
    """Função auxiliar para carregar e filtrar ``peracarida_vlm_3d_ready.jsonl``."""
    return PeracaridaVLMDataset(
        jsonl_path=jsonl_path,
        orders=orders,
        require_lateral_body=require_lateral_body,
        require_dorsal_body=require_dorsal_body,
        require_lateral=require_lateral,
        require_dorsal=require_dorsal,
        required_views=required_views,
        safe_only=safe_only,
        provenance_status=provenance_status,
        image_root=image_root,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspeciona e filtra registros de peracarida_vlm_3d_ready.jsonl."
    )
    parser.add_argument(
        "jsonl_path",
        type=Path,
        help="Caminho para peracarida_vlm_3d_ready.jsonl.",
    )
    parser.add_argument(
        "--order",
        dest="orders",
        action="append",
        help="Filtra por ordem (pode ser repetido, ex.: --order Cumacea --order Amphipoda).",
    )
    parser.add_argument(
        "--lateral-body",
        action="store_true",
        help="Exige presença de vista lateral_body.",
    )
    parser.add_argument(
        "--dorsal-body",
        action="store_true",
        help="Exige presença de vista dorsal_body.",
    )
    parser.add_argument(
        "--safe-only",
        action="store_true",
        help="Filtra apenas registros marcados como SAFE_SINGLE_TYPE.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Pasta local opcional para resolver caminhos dos recortes PNG pelo nome do arquivo.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Quantidade de exemplos a exibir no terminal (padrão: 5).",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    dataset = load_vlm_dataset(
        args.jsonl_path,
        orders=args.orders,
        require_lateral_body=args.lateral_body,
        require_dorsal_body=args.dorsal_body,
        safe_only=args.safe_only,
        image_root=args.image_root,
    )
    print(json.dumps(dataset.summary(), ensure_ascii=False, indent=2))
    if args.limit > 0 and len(dataset) > 0:
        print(f"\nPrimeiros {min(args.limit, len(dataset))} registros:")
        for sample in dataset[: args.limit]:
            print(
                f"  - [{sample.order_corrected}] {sample.species_name} "
                f"({sample.provenance_guard_status}) | "
                f"lat={len(sample.lateral_views)}, dor={len(sample.dorsal_views)}"
            )


if __name__ == "__main__":
    main()
