"""Remediadores dinâmicos guiados por data_quality_contract.json (texto + imagem)."""

from .text_remediator import remediate_text_records
from .image_remediator import remediate_image_records

__all__ = ["remediate_text_records", "remediate_image_records"]
