#!/bin/bash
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
