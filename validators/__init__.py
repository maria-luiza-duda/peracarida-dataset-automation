"""Especialistas de validação de texto (descrições × PDFs) e imagem (recortes × pranchas)."""

from .text_validator import TextAuditVerdict, validate_text_records
from .image_validator import ImageAuditVerdict, validate_image_records

__all__ = [
    "TextAuditVerdict",
    "ImageAuditVerdict",
    "validate_text_records",
    "validate_image_records",
]
