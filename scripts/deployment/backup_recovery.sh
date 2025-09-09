#!/bin/bash

# MLM Leadership Prediction - Backup and Recovery Script
# Este script crea respaldos del sistema y permite recuperación automática

set -e  # Salir si hay algún error

# Configuración
PROJECT_ROOT="/home/saywite/Documents/sifrah/ml-prediction"
BACKUP_DIR="$PROJECT_ROOT/backups"
DATE=$(date +%Y%m%d_%H%M%S)
BACKUP_NAME="mlm_system_backup_$DATE"

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Función para mostrar mensajes
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Función para crear backup
create_backup() {
    log_info "Creando backup del sistema MLM..."
    
    # Crear directorio de backup si no existe
    mkdir -p "$BACKUP_DIR"
    
    # Crear backup del entorno virtual
    log_info "Respaldando entorno virtual..."
    tar -czf "$BACKUP_DIR/${BACKUP_NAME}_venv.tar.gz" -C "$PROJECT_ROOT" venv/
    
    # Crear backup de archivos de configuración
    log_info "Respaldando archivos de configuración..."
    tar -czf "$BACKUP_DIR/${BACKUP_NAME}_config.tar.gz" -C "$PROJECT_ROOT" \
        requirements.txt config.py *.md *.sh
    
    # Crear backup de scripts Python
    log_info "Respaldando scripts Python..."
    tar -czf "$BACKUP_DIR/${BACKUP_NAME}_scripts.tar.gz" -C "$PROJECT_ROOT" \
        *.py
    
    # Crear backup de directorios de datos
    if [ -d "$PROJECT_ROOT/data" ] && [ "$(ls -A $PROJECT_ROOT/data)" ]; then
        log_info "Respaldando directorio de datos..."
        tar -czf "$BACKUP_DIR/${BACKUP_NAME}_data.tar.gz" -C "$PROJECT_ROOT" data/
    fi
    
    # Crear backup de modelos entrenados
    if [ -d "$PROJECT_ROOT/models" ] && [ "$(ls -A $PROJECT_ROOT/models)" ]; then
        log_info "Respaldando modelos entrenados..."
        tar -czf "$BACKUP_DIR/${BACKUP_NAME}_models.tar.gz" -C "$PROJECT_ROOT" models/
    fi
    
    # Crear backup de resultados
    if [ -d "$PROJECT_ROOT/results" ] && [ "$(ls -A $PROJECT_ROOT/results)" ]; then
        log_info "Respaldando resultados..."
        tar -czf "$BACKUP_DIR/${BACKUP_NAME}_results.tar.gz" -C "$PROJECT_ROOT" results/
    fi
    
    # Crear archivo de información del backup
    cat > "$BACKUP_DIR/${BACKUP_NAME}_info.txt" << EOF
MLM Leadership Prediction System - Backup Information
====================================================

Backup Date: $(date)
Backup Name: $BACKUP_NAME
System Version: 1.0.0
Python Version: $(python3 --version 2>/dev/null || echo "Unknown")
Project Root: $PROJECT_ROOT

Backup Contents:
- Environment Virtual: ${BACKUP_NAME}_venv.tar.gz
- Configuration Files: ${BACKUP_NAME}_config.tar.gz
- Python Scripts: ${BACKUP_NAME}_scripts.tar.gz
- Data Directory: ${BACKUP_NAME}_data.tar.gz
- Trained Models: ${BACKUP_NAME}_models.tar.gz
- Results: ${BACKUP_NAME}_results.tar.gz

System Status: $(if [ -f "$PROJECT_ROOT/venv/bin/activate" ]; then echo "Virtual Environment: OK"; else echo "Virtual Environment: MISSING"; fi)
MongoDB Status: $(if command -v mongod &> /dev/null && pgrep -x "mongod" > /dev/null; then echo "MongoDB: RUNNING"; else echo "MongoDB: NOT RUNNING"; fi)

Recovery Instructions:
1. Extract all backup files to the project root
2. Recreate virtual environment: python3 -m venv venv
3. Activate environment: source venv/bin/activate
4. Install dependencies: pip install -r requirements.txt
5. Restore data and models from backup
6. Test system: python3 test_system.py

Created by: Backup Script
EOF
    
    log_success "Backup completado: $BACKUP_NAME"
    log_info "Ubicación: $BACKUP_DIR"
    
    # Mostrar tamaño del backup
    total_size=$(du -sh "$BACKUP_DIR/${BACKUP_NAME}_"* | awk '{sum+=$1} END {print sum}')
    log_info "Tamaño total del backup: $total_size"
}

# Función para listar backups disponibles
list_backups() {
    log_info "Backups disponibles:"
    
    if [ ! -d "$BACKUP_DIR" ] || [ -z "$(ls -A $BACKUP_DIR 2>/dev/null)" ]; then
        log_warning "No hay backups disponibles"
        return
    fi
    
    echo
    echo "Fecha y Hora          | Nombre del Backup          | Tamaño"
    echo "----------------------|----------------------------|---------"
    
    for info_file in "$BACKUP_DIR"/mlm_system_backup_*_info.txt; do
        if [ -f "$info_file" ]; then
            backup_name=$(basename "$info_file" _info.txt)
            backup_date=$(echo "$backup_name" | sed 's/mlm_system_backup_//')
            formatted_date=$(echo "$backup_date" | sed 's/_/ /')
            
            # Calcular tamaño total del backup
            total_size=0
            for file in "$BACKUP_DIR"/"$backup_name"_*.tar.gz; do
                if [ -f "$file" ]; then
                    size=$(du -h "$file" | cut -f1)
                    total_size="$size"
                fi
            done
            
            printf "%-22s | %-26s | %s\n" "$formatted_date" "$backup_name" "$total_size"
        fi
    done
}

# Función para restaurar desde backup
restore_backup() {
    if [ -z "$1" ]; then
        log_error "Debe especificar el nombre del backup a restaurar"
        log_info "Uso: $0 restore <backup_name>"
        log_info "Ejemplo: $0 restore mlm_system_backup_20240819_143000"
        exit 1
    fi
    
    backup_name="$1"
    backup_path="$BACKUP_DIR/$backup_name"
    
    if [ ! -d "$BACKUP_DIR" ] || [ ! -f "$BACKUP_DIR/${backup_name}_info.txt" ]; then
        log_error "Backup '$backup_name' no encontrado"
        list_backups
        exit 1
    fi
    
    log_warning "¿Está seguro de que desea restaurar desde el backup '$backup_name'?"
    log_warning "Esto sobrescribirá los archivos actuales del sistema."
    read -p "Escriba 'SI' para confirmar: " confirmation
    
    if [ "$confirmation" != "SI" ]; then
        log_info "Restauración cancelada"
        exit 0
    fi
    
    log_info "Iniciando restauración desde backup: $backup_name"
    
    # Crear backup del estado actual antes de restaurar
    log_info "Creando backup del estado actual antes de restaurar..."
    create_backup
    
    # Restaurar archivos de configuración
    log_info "Restaurando archivos de configuración..."
    tar -xzf "$BACKUP_DIR/${backup_name}_config.tar.gz" -C "$PROJECT_ROOT"
    
    # Restaurar scripts Python
    log_info "Restaurando scripts Python..."
    tar -xzf "$BACKUP_DIR/${backup_name}_scripts.tar.gz" -C "$PROJECT_ROOT"
    
    # Restaurar directorio de datos
    if [ -f "$BACKUP_DIR/${backup_name}_data.tar.gz" ]; then
        log_info "Restaurando directorio de datos..."
        tar -xzf "$BACKUP_DIR/${backup_name}_data.tar.gz" -C "$PROJECT_ROOT"
    fi
    
    # Restaurar modelos entrenados
    if [ -f "$BACKUP_DIR/${backup_name}_models.tar.gz" ]; then
        log_info "Restaurando modelos entrenados..."
        tar -xzf "$BACKUP_DIR/${backup_name}_models.tar.gz" -C "$PROJECT_ROOT"
    fi
    
    # Restaurar resultados
    if [ -f "$BACKUP_DIR/${backup_name}_results.tar.gz" ]; then
        log_info "Restaurando resultados..."
        tar -xzf "$BACKUP_DIR/${backup_name}_results.tar.gz" -C "$PROJECT_ROOT"
    fi
    
    # Recrear entorno virtual
    log_info "Recreando entorno virtual..."
    if [ -d "$PROJECT_ROOT/venv" ]; then
        rm -rf "$PROJECT_ROOT/venv"
    fi
    cd "$PROJECT_ROOT"
    python3 -m venv venv
    
    # Instalar dependencias
    log_info "Instalando dependencias..."
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    
    log_success "Restauración completada exitosamente"
    log_info "El sistema ha sido restaurado desde: $backup_name"
}

# Función para limpiar backups antiguos
cleanup_backups() {
    if [ -z "$1" ]; then
        log_error "Debe especificar el número de días para mantener backups"
        log_info "Uso: $0 cleanup <days>"
        log_info "Ejemplo: $0 cleanup 30 (mantener solo backups de los últimos 30 días)"
        exit 1
    fi
    
    days="$1"
    log_info "Limpiando backups más antiguos de $days días..."
    
    if [ ! -d "$BACKUP_DIR" ]; then
        log_warning "No hay directorio de backups para limpiar"
        return
    fi
    
    # Encontrar backups antiguos
    old_backups=$(find "$BACKUP_DIR" -name "mlm_system_backup_*" -type f -mtime +$days)
    
    if [ -z "$old_backups" ]; then
        log_info "No hay backups antiguos para eliminar"
        return
    fi
    
    log_warning "Se eliminarán los siguientes backups antiguos:"
    echo "$old_backups"
    echo
    
    read -p "¿Continuar? (y/N): " confirmation
    if [ "$confirmation" != "y" ] && [ "$confirmation" != "Y" ]; then
        log_info "Limpieza cancelada"
        return
    fi
    
    # Eliminar backups antiguos
    echo "$old_backups" | xargs rm -f
    log_success "Limpieza completada"
}

# Función para verificar integridad del backup
verify_backup() {
    if [ -z "$1" ]; then
        log_error "Debe especificar el nombre del backup a verificar"
        log_info "Uso: $0 verify <backup_name>"
        exit 1
    fi
    
    backup_name="$1"
    log_info "Verificando integridad del backup: $backup_name"
    
    # Verificar que todos los archivos del backup existan
    missing_files=()
    
    for ext in "venv.tar.gz" "config.tar.gz" "scripts.tar.gz" "data.tar.gz" "models.tar.gz" "results.tar.gz"; do
        file="$BACKUP_DIR/${backup_name}_$ext"
        if [ ! -f "$file" ]; then
            missing_files+=("$file")
        fi
    done
    
    if [ ${#missing_files[@]} -eq 0 ]; then
        log_success "Todos los archivos del backup están presentes"
    else
        log_error "Archivos faltantes en el backup:"
        for file in "${missing_files[@]}"; do
            echo "  - $file"
        done
        return 1
    fi
    
    # Verificar que los archivos tar.gz no estén corruptos
    log_info "Verificando integridad de archivos comprimidos..."
    
    for ext in "venv.tar.gz" "config.tar.gz" "scripts.tar.gz" "data.tar.gz" "models.tar.gz" "results.tar.gz"; do
        file="$BACKUP_DIR/${backup_name}_$ext"
        if [ -f "$file" ]; then
            if tar -tzf "$file" >/dev/null 2>&1; then
                log_success "✓ $ext: OK"
            else
                log_error "✗ $ext: CORRUPTO"
                return 1
            fi
        fi
    done
    
    log_success "Verificación de integridad completada exitosamente"
}

# Función para mostrar ayuda
show_help() {
    echo "MLM Leadership Prediction - Backup and Recovery Script"
    echo "======================================================"
    echo
    echo "Uso: $0 <comando> [opciones]"
    echo
    echo "Comandos disponibles:"
    echo "  backup                    Crear backup completo del sistema"
    echo "  list                      Listar backups disponibles"
    echo "  restore <backup_name>     Restaurar sistema desde backup"
    echo "  verify <backup_name>      Verificar integridad de backup"
    echo "  cleanup <days>            Limpiar backups más antiguos de X días"
    echo "  help                      Mostrar esta ayuda"
    echo
    echo "Ejemplos:"
    echo "  $0 backup                           # Crear backup"
    echo "  $0 list                             # Listar backups"
    echo "  $0 restore mlm_system_backup_20240819_143000  # Restaurar"
    echo "  $0 verify mlm_system_backup_20240819_143000   # Verificar"
    echo "  $0 cleanup 30                       # Mantener solo 30 días"
    echo
    echo "Ubicación del proyecto: $PROJECT_ROOT"
    echo "Directorio de backups: $BACKUP_DIR"
}

# Función principal
main() {
    case "${1:-help}" in
        "backup")
            create_backup
            ;;
        "list")
            list_backups
            ;;
        "restore")
            restore_backup "$2"
            ;;
        "verify")
            verify_backup "$2"
            ;;
        "cleanup")
            cleanup_backups "$2"
            ;;
        "help"|*)
            show_help
            ;;
    esac
}

# Ejecutar función principal
main "$@" 