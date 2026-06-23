"""
Paquete de procesamiento de ontología para análisis de sentimiento.

Este paquete proporciona herramientas para trabajar con la ontología
RDF del proyecto, incluyendo enriquecimiento semántico de texto.
"""

from .enricher import OntologyEnricher

__all__ = ["OntologyEnricher"]
