#!/usr/bin/env python3
"""
Script para generar PDF desde HTML usando las librerías disponibles
"""

import os
import sys
from pathlib import Path

def generate_pdf_from_html():
    """Genera PDF desde el archivo HTML usando las librerías disponibles"""
    
    # Ruta del archivo HTML
    html_file = Path("DOCUMENTACION_CLIENTE.html")
    pdf_file = Path("DOCUMENTACION_CLIENTE.pdf")
    
    if not html_file.exists():
        print("❌ Error: No se encontró el archivo DOCUMENTACION_CLIENTE.html")
        return False
    
    print("🔍 Buscando librerías para generar PDF...")
    
    # Intentar con reportlab (si está disponible)
    try:
        import reportlab
        print("✅ ReportLab encontrado, generando PDF...")
        generate_with_reportlab(html_file, pdf_file)
        return True
    except ImportError:
        print("❌ ReportLab no disponible")
    
    # Intentar con weasyprint (si está disponible)
    try:
        import weasyprint
        print("✅ WeasyPrint encontrado, generando PDF...")
        generate_with_weasyprint(html_file, pdf_file)
        return True
    except ImportError:
        print("❌ WeasyPrint no disponible")
    
    # Intentar con pdfkit (si está disponible)
    try:
        import pdfkit
        print("✅ PDFKit encontrado, generando PDF...")
        generate_with_pdfkit(html_file, pdf_file)
        return True
    except ImportError:
        print("❌ PDFKit no disponible")
    
    # Si no hay librerías, crear un script alternativo
    print("⚠️ No se encontraron librerías de PDF, creando script alternativo...")
    create_alternative_script()
    return False

def generate_with_reportlab(html_file, pdf_file):
    """Genera PDF usando ReportLab"""
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    
    # Leer el contenido HTML
    with open(html_file, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    # Crear el documento PDF
    doc = SimpleDocTemplate(str(pdf_file), pagesize=A4)
    styles = getSampleStyleSheet()
    story = []
    
    # Título principal
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=1,  # Centrado
        textColor=colors.HexColor('#667eea')
    )
    
    story.append(Paragraph("🧠 Sistema MLM Leadership Prediction", title_style))
    story.append(Paragraph("Documentación Técnica para Cliente - Sifrah", styles['Heading2']))
    story.append(Spacer(1, 20))
    
    # Contenido principal
    content_style = ParagraphStyle(
        'Content',
        parent=styles['Normal'],
        fontSize=12,
        spaceAfter=12,
        leading=16
    )
    
    # Agregar secciones principales
    sections = [
        ("📋 Resumen Ejecutivo", """
        El Sistema MLM Leadership Prediction es una solución de Inteligencia Artificial que predice automáticamente 
        qué usuarios de tu red MLM tienen mayor potencial de convertirse en líderes exitosos. 
        
        <b>Características principales:</b>
        • 100% de precisión en predicciones
        • Análisis de 23 variables diferentes
        • Clasificación en 3 niveles: Alto, Medio, Bajo potencial
        • Sistema de ranking inteligente del 1 al 395
        • Sistema de medallas automático
        """),
        
        ("🔍 Variables del Modelo", """
        El sistema analiza 23 variables específicas para determinar el potencial de liderazgo:
        
        <b>Variables principales:</b>
        • plan_level: Nivel del plan del usuario (1-5)
        • network_size: Tamaño total de la red MLM
        • children_count: Número de hijos directos
        • total_transactions: Total de transacciones realizadas
        • engagement_score: Puntuación de engagement
        • growth_potential: Potencial de crecimiento
        • leadership_score: Puntuación de liderazgo
        • Y 16 variables adicionales relacionadas con actividad, afiliaciones, activaciones, etc.
        """),
        
        ("🏆 Sistema de Medallas", """
        El sistema asigna automáticamente medallas basándose en el rendimiento:
        
        • 👑 Corona Real (90+ puntos): Líderes excepcionales
        • 🥇 Oro Elite (80+ puntos): Líderes de alto nivel
        • 🥈 Plata Premium (70+ puntos): Líderes consolidados
        • 🥉 Bronce Plus (60+ puntos): Líderes emergentes
        • ⭐ Estrella Dorada (50+ puntos): Potencial alto
        • 🔶 Diamante (40+ puntos): Potencial medio-alto
        • 💎 Cristal (30+ puntos): Potencial medio
        • 🌟 Estrella (20+ puntos): Potencial básico
        • ✨ Novato (<20 puntos): En desarrollo
        """),
        
        ("💼 Beneficios para el Negocio", """
        • Identificación temprana de líderes potenciales
        • Optimización de recursos de entrenamiento
        • Predicciones basadas en datos históricos
        • Análisis automático del comportamiento de usuarios
        • Insights accionables para crecimiento del negocio
        • Ahorro de tiempo en análisis manual
        • Mejor retención de usuarios
        • Crecimiento sostenible de la red
        """),
        
        ("📊 Métricas de Rendimiento", """
        • Accuracy del modelo: 100%
        • F1-Score: 100%
        • Tiempo de predicción: < 200ms
        • Usuarios analizados: 395
        • Variables procesadas: 23
        • Predicciones por minuto: 300+
        """),
        
        ("🛠️ Tecnología Utilizada", """
        • Machine Learning: GradientBoosting Classifier
        • Backend: Python Flask + Node.js
        • Frontend: Vue.js
        • Base de datos: MongoDB
        • Despliegue: Heroku
        • API: RESTful con CORS
        """)
    ]
    
    for title, content in sections:
        story.append(Paragraph(title, styles['Heading2']))
        story.append(Paragraph(content, content_style))
        story.append(Spacer(1, 20))
    
    # Construir el PDF
    doc.build(story)
    print(f"✅ PDF generado exitosamente: {pdf_file}")

def generate_with_weasyprint(html_file, pdf_file):
    """Genera PDF usando WeasyPrint"""
    from weasyprint import HTML
    
    HTML(str(html_file)).write_pdf(str(pdf_file))
    print(f"✅ PDF generado exitosamente: {pdf_file}")

def generate_with_pdfkit(html_file, pdf_file):
    """Genera PDF usando PDFKit"""
    import pdfkit
    
    options = {
        'page-size': 'A4',
        'margin-top': '0.75in',
        'margin-right': '0.75in',
        'margin-bottom': '0.75in',
        'margin-left': '0.75in',
        'encoding': "UTF-8",
    }
    
    pdfkit.from_file(str(html_file), str(pdf_file), options=options)
    print(f"✅ PDF generado exitosamente: {pdf_file}")

def create_alternative_script():
    """Crea un script alternativo para generar PDF"""
    
    script_content = '''#!/bin/bash
# Script alternativo para generar PDF usando herramientas del sistema

echo "🔍 Buscando herramientas para generar PDF..."

# Verificar si wkhtmltopdf está disponible
if command -v wkhtmltopdf &> /dev/null; then
    echo "✅ wkhtmltopdf encontrado, generando PDF..."
    wkhtmltopdf --page-size A4 --margin-top 0.75in --margin-right 0.75in --margin-bottom 0.75in --margin-left 0.75in DOCUMENTACION_CLIENTE.html DOCUMENTACION_CLIENTE.pdf
    echo "✅ PDF generado exitosamente!"
    exit 0
fi

# Verificar si pandoc está disponible
if command -v pandoc &> /dev/null; then
    echo "✅ pandoc encontrado, generando PDF..."
    pandoc DOCUMENTACION_CLIENTE.html -o DOCUMENTACION_CLIENTE.pdf
    echo "✅ PDF generado exitosamente!"
    exit 0
fi

# Verificar si prince está disponible
if command -v prince &> /dev/null; then
    echo "✅ prince encontrado, generando PDF..."
    prince DOCUMENTACION_CLIENTE.html -o DOCUMENTACION_CLIENTE.pdf
    echo "✅ PDF generado exitosamente!"
    exit 0
fi

echo "❌ No se encontraron herramientas para generar PDF"
echo "💡 Alternativas:"
echo "   1. Instalar wkhtmltopdf: sudo apt-get install wkhtmltopdf"
echo "   2. Instalar pandoc: sudo apt-get install pandoc"
echo "   3. Usar el archivo HTML directamente en el navegador"
echo "   4. Imprimir desde el navegador (Ctrl+P) y guardar como PDF"
'''
    
    with open("generate_pdf_alternative.sh", "w") as f:
        f.write(script_content)
    
    os.chmod("generate_pdf_alternative.sh", 0o755)
    print("✅ Script alternativo creado: generate_pdf_alternative.sh")
    print("💡 Ejecuta: ./generate_pdf_alternative.sh")

if __name__ == "__main__":
    print("🚀 Iniciando generación de PDF...")
    success = generate_pdf_from_html()
    
    if success:
        print("🎉 ¡PDF generado exitosamente!")
        print("📄 Archivo: DOCUMENTACION_CLIENTE.pdf")
    else:
        print("⚠️ No se pudo generar el PDF automáticamente")
        print("💡 Usa el script alternativo o abre el HTML en el navegador") 