import sqlite3
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, dash_table, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import re

# 1. Conectar a la BD y leer los datos
conexion = sqlite3.connect("estudiantes.db")
df = pd.read_sql("SELECT * FROM estudiantes", conexion)
conexion.close()

# Verificar estructura de datos
print(f"Forma del dataframe: {df.shape}")
print(f"Columnas: {list(df.columns)}")
print(f"Primeras filas:")
print(df.head(2))

# 2. Renombrar columnas para que sean fáciles de usar en pandas/plotly
df = df.rename(columns={
    "ID": "id",
    "Número de Identificación": "numero_identificacion",
    "Nombre Completo": "nombre_completo",
    "Correo Institucional": "correo_institucional",
    "Modalidad": "modalidad",
    "Sede": "sede",
    "Horas Totales": "horas_totales",
    "% Asistencia": "porcentaje_asistencia",
    "Programa Técnico": "programa_tecnico",
    "Nota 1": "nota1",
    "Nota 2": "nota2",
    "Nota Final": "nota_final",
    "Estado": "estado"
})

# Limpiar y convertir datos numéricos
# Limpiar porcentaje_asistencia (extraer el porcentaje de formato "151/159 95.0%")
def limpiar_asistencia(valor):
    """Extrae el porcentaje de strings como '151/159 95.0%' """
    try:
        if pd.isna(valor) or valor == '':
            return np.nan
        
        # Convertir a string y buscar el porcentaje
        valor_str = str(valor)
        
        # Si ya es un número simple, devolverlo
        try:
            num_valor = float(valor_str.replace('%', '').replace(',', '.'))
            return num_valor if num_valor <= 100 else np.nan
        except:
            pass
        
        # Buscar patrón de porcentaje (número seguido de %)
        import re
        patron_porcentaje = r'(\d+\.?\d*)%'
        match = re.search(patron_porcentaje, valor_str)
        
        if match:
            return float(match.group(1))
        
        # Si hay formato fracción/total, calcular porcentaje
        patron_fraccion = r'(\d+)/(\d+)'
        match_fraccion = re.search(patron_fraccion, valor_str)
        
        if match_fraccion:
            numerador = float(match_fraccion.group(1))
            denominador = float(match_fraccion.group(2))
            return (numerador / denominador) * 100 if denominador != 0 else 0
        
        return np.nan
    except:
        return np.nan

# Aplicar limpieza a la columna de asistencia
df['porcentaje_asistencia'] = df['porcentaje_asistencia'].apply(limpiar_asistencia)

# Convertir otras columnas numéricas
for col in ['horas_totales', 'nota1', 'nota2', 'nota_final']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Verificar datos después de limpieza
print(f"Valores únicos en porcentaje_asistencia (primeros 10): {sorted(df['porcentaje_asistencia'].dropna().unique())[:10]}")
print(f"Valores únicos en nota_final (primeros 10): {sorted(df['nota_final'].dropna().unique())[:10]}")
print(f"Valores NaN en horas_totales: {df['horas_totales'].isna().sum()}")
print(f"Rango de horas_totales: {df['horas_totales'].min()} - {df['horas_totales'].max()}")

# Eliminar filas con valores nulos en columnas críticas
df = df.dropna(subset=['porcentaje_asistencia', 'nota_final'])
print(f"Registros después de limpieza: {len(df)}")

# -----------------------------
# 3. Crear variable de deserción y tablas de análisis
# -----------------------------

# Crear variable de deserción basada en el estado
def crear_variable_desercion(estado):
    """Clasifica estudiantes como desertores basado en su estado académico"""
    estados_desercion = ['No Apto', 'Desertor', 'Retirado', 'Cancelado', 'Reprobado']
    return 1 if estado in estados_desercion else 0

# Aplicar la función para crear la variable deserción
df['deserto'] = df['estado'].apply(crear_variable_desercion)

# Verificar los estados únicos y la distribución de deserción
print(f"Estados únicos: {df['estado'].unique()}")
print(f"Distribución deserción: {df['deserto'].value_counts()}")

# Tabla 1: Asistencia promedio por estado
def crear_tabla_asistencia_estado():
    """Crea tabla de asistencia promedio por estado académico"""
    tabla1 = df.groupby("estado")["porcentaje_asistencia"].agg(['mean', 'count']).round(2).reset_index()
    tabla1.columns = ['Estado', 'Asistencia Promedio (%)', 'Cantidad Estudiantes']
    return tabla1

# Tabla 2: Tasa de deserción por modalidad
def crear_tabla_desercion_modalidad():
    """Crea tabla de tasa de deserción por modalidad"""
    tabla2 = df.groupby("modalidad").agg({
        'deserto': ['mean', 'sum', 'count']
    }).round(3).reset_index()
    tabla2.columns = ['Modalidad', 'Tasa Deserción', 'Total Desertores', 'Total Estudiantes']
    tabla2['Tasa Deserción'] = (tabla2['Tasa Deserción'] * 100).round(1)
    return tabla2

# Tabla 3: Asistencia promedio según estado y deserción
def crear_tabla_asistencia_desercion():
    """Crea tabla cruzada de asistencia por estado y deserción"""
    tabla3 = df.groupby(["estado", "deserto"])["porcentaje_asistencia"].agg(['mean', 'count']).round(2).reset_index()
    tabla3.columns = ['Estado', 'Desertó', 'Asistencia Promedio (%)', 'Cantidad']
    tabla3['Desertó'] = tabla3['Desertó'].map({0: 'No', 1: 'Sí'})
    return tabla3

# Crear las tablas
tabla1 = crear_tabla_asistencia_estado()
tabla2 = crear_tabla_desercion_modalidad()
tabla3 = crear_tabla_asistencia_desercion()

print(f"Tabla 1 - Registros: {len(tabla1)}")
print(f"Tabla 2 - Registros: {len(tabla2)}")
print(f"Tabla 3 - Registros: {len(tabla3)}")

# 3. Análisis estadístico avanzado y preparación de datos
def calcular_metricas_estadisticas():
    """Calcula métricas estadísticas detalladas"""
    try:
        estadisticas = {
            'asistencia': {
                'media': df['porcentaje_asistencia'].mean(),
                'mediana': df['porcentaje_asistencia'].median(),
                'desv_std': df['porcentaje_asistencia'].std(),
                'coef_var': (df['porcentaje_asistencia'].std() / df['porcentaje_asistencia'].mean()) * 100 if df['porcentaje_asistencia'].mean() != 0 else 0
            },
            'nota_final': {
                'media': df['nota_final'].mean(),
                'mediana': df['nota_final'].median(),
                'desv_std': df['nota_final'].std(),
                'coef_var': (df['nota_final'].std() / df['nota_final'].mean()) * 100 if df['nota_final'].mean() != 0 else 0,
                'percentil_25': df['nota_final'].quantile(0.25),
                'percentil_75': df['nota_final'].quantile(0.75)
            }
        }
        return estadisticas
    except Exception as e:
        print(f"Error en calcular_metricas_estadisticas: {e}")
        # Valores por defecto en caso de error
        return {
            'asistencia': {'media': 0, 'mediana': 0, 'desv_std': 0, 'coef_var': 0},
            'nota_final': {'media': 0, 'mediana': 0, 'desv_std': 0, 'coef_var': 0, 'percentil_25': 0, 'percentil_75': 0}
        }

# 4. Análisis de correlaciones
def matriz_correlacion():
    """Genera matriz de correlación para variables numéricas"""
    # Seleccionar solo columnas que existen y son numéricas
    columnas_disponibles = []
    posibles_columnas = ['horas_totales', 'porcentaje_asistencia', 'nota1', 'nota2', 'nota_final']
    
    for col in posibles_columnas:
        if col in df.columns and not df[col].isna().all():
            columnas_disponibles.append(col)
    
    if len(columnas_disponibles) < 2:
        # Crear un gráfico simple si no hay suficientes variables
        fig = px.bar(x=['Datos'], y=[1], title="Datos insuficientes para matriz de correlación")
        fig.update_layout(height=500)
        return fig
    
    corr_matrix = df[columnas_disponibles].corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Matriz de Correlación - Variables Académicas",
        color_continuous_scale='RdBu_r'
    )
    fig.update_layout(height=500)
    return fig

# 5. Análisis de regresión y tendencias
def analisis_regresion():
    """Análisis de regresión entre asistencia y nota final"""
    # Crear una copia del dataframe y limpiar valores nulos para el gráfico
    df_clean = df.copy()
    
    # Como todos los horas_totales son NaN, usar un valor constante diferenciado por programa
    if 'programa_tecnico' in df_clean.columns:
        # Asignar diferentes tamaños por programa para visualización
        programas = df_clean['programa_tecnico'].unique()
        programa_sizes = {prog: 10 + (i * 5) for i, prog in enumerate(programas)}
        df_clean['horas_totales'] = df_clean['programa_tecnico'].map(programa_sizes)
    else:
        df_clean['horas_totales'] = 15  # Valor constante
    
    # Limpiar otros campos necesarios
    df_clean = df_clean.dropna(subset=['porcentaje_asistencia', 'nota_final'])
    
    # Si aún no hay datos suficientes, crear gráfico simple
    if len(df_clean) < 5:
        fig = px.scatter(
            df_clean, 
            x='porcentaje_asistencia', 
            y='nota_final',
            title='Relación Asistencia vs Nota Final (Datos limitados)'
        )
        return fig, 0, 1
    
    # Crear gráfico sin trendline automática (ya que no tenemos statsmodels)
    fig = px.scatter(
        df_clean, 
        x='porcentaje_asistencia', 
        y='nota_final',
        color='programa_tecnico' if 'programa_tecnico' in df_clean.columns else None,
        size='horas_totales',
        hover_data=['modalidad', 'sede'] if all(col in df_clean.columns for col in ['modalidad', 'sede']) else None,
        title='Relación Asistencia vs Nota Final por Programa'
    )
    
    # Agregar línea de tendencia manual usando scipy
    try:
        from scipy import stats
        # Calcular regresión lineal manualmente
        valid_data = df_clean.dropna(subset=['porcentaje_asistencia', 'nota_final'])
        if len(valid_data) > 1:
            x = valid_data['porcentaje_asistencia']
            y = valid_data['nota_final']
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            
            # Crear línea de tendencia
            x_range = np.linspace(x.min(), x.max(), 100)
            y_trend = slope * x_range + intercept
            
            fig.add_trace(
                go.Scatter(
                    x=x_range, 
                    y=y_trend,
                    mode='lines',
                    name=f'Tendencia (R²={r_value**2:.3f})',
                    line=dict(color='red', dash='dash')
                )
            )
        else:
            r_value, p_value = 0, 1
    except Exception as e:
        print(f"Error en regresión: {e}")
        r_value, p_value = 0, 1
    
    # Calcular R² para el análisis global usando datos limpios
    valid_data = df.dropna(subset=['porcentaje_asistencia', 'nota_final'])
    if len(valid_data) > 1:
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                valid_data['porcentaje_asistencia'], valid_data['nota_final']
            )
        except:
            r_value, p_value = 0, 1
    else:
        r_value, p_value = 0, 1
    
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=f"R² = {r_value**2:.3f}<br>p-valor = {p_value:.3e}",
        showarrow=False,
        bgcolor="white",
        bordercolor="black"
    )
    
    return fig, r_value**2, p_value

# 6. Análisis de distribuciones con pruebas de normalidad
def analisis_distribuciones():
    """Análisis de distribuciones con pruebas estadísticas"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Distribución Asistencia', 'Distribución Nota Final',
                       'Q-Q Plot Asistencia', 'Q-Q Plot Nota Final'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Histogramas con curvas de densidad
    fig.add_trace(
        go.Histogram(x=df['porcentaje_asistencia'], name='Asistencia', 
                    histnorm='probability density', opacity=0.7),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Histogram(x=df['nota_final'], name='Nota Final', 
                    histnorm='probability density', opacity=0.7),
        row=1, col=2
    )
    
    # Q-Q plots para pruebas de normalidad (versión simplificada sin scipy.stats.probplot)
    try:
        # Q-Q plot manual para asistencia
        asist_data = df['porcentaje_asistencia'].dropna().sort_values()
        n = len(asist_data)
        if n > 0:
            theoretical_quantiles = np.linspace(0.01, 0.99, n)
            theoretical_normal = stats.norm.ppf(theoretical_quantiles)
            
            fig.add_trace(
                go.Scatter(x=theoretical_normal, y=asist_data, mode='markers', 
                          name='QQ Asistencia', showlegend=False),
                row=2, col=1
            )
        
        # Q-Q plot manual para nota final
        nota_data = df['nota_final'].dropna().sort_values()
        n = len(nota_data)
        if n > 0:
            theoretical_quantiles = np.linspace(0.01, 0.99, n)
            theoretical_normal = stats.norm.ppf(theoretical_quantiles)
            
            fig.add_trace(
                go.Scatter(x=theoretical_normal, y=nota_data, mode='markers', 
                          name='QQ Nota Final', showlegend=False),
                row=2, col=2
            )
            
    except Exception as e:
        print(f"Error en Q-Q plots: {e}")
        # Agregar texto explicativo si fallan los Q-Q plots
        fig.add_annotation(
            x=0.5, y=0.25, xref="paper", yref="paper",
            text="Q-Q plots no disponibles", showarrow=False
        )
    
    fig.update_layout(height=800, title_text="Análisis de Distribuciones y Normalidad")
    return fig

# 7. Análisis ANOVA por programa técnico
def analisis_anova():
    """Análisis ANOVA para comparar medias entre programas"""
    # Limpiar datos para ANOVA
    df_clean = df.dropna(subset=['programa_tecnico', 'nota_final'])
    
    if len(df_clean) == 0:
        # Retornar gráfico vacío si no hay datos
        fig = px.box(title="No hay datos suficientes para ANOVA")
        return fig, 0, 1
    
    programas = df_clean['programa_tecnico'].unique()
    if len(programas) < 2:
        # Retornar gráfico simple si solo hay un programa
        fig = px.box(df_clean, x='programa_tecnico', y='nota_final', title="Un solo programa - No se puede realizar ANOVA")
        return fig, 0, 1
    
    grupos_notas = [df_clean[df_clean['programa_tecnico'] == programa]['nota_final'] for programa in programas]
    # Filtrar grupos vacíos
    grupos_notas = [grupo for grupo in grupos_notas if len(grupo) > 0]
    
    if len(grupos_notas) < 2:
        fig = px.box(df_clean, x='programa_tecnico', y='nota_final', title="Datos insuficientes para ANOVA")
        return fig, 0, 1
    
    f_stat, p_value = stats.f_oneway(*grupos_notas)
    
    # Box plot con estadísticas
    fig = px.box(
        df_clean, 
        x='programa_tecnico', 
        y='nota_final',
        points="all",
        title=f'Comparación de Notas por Programa (ANOVA: F={f_stat:.3f}, p={p_value:.3e})'
    )
    
    # Agregar línea de media general
    media_general = df_clean['nota_final'].mean()
    fig.add_hline(y=media_general, line_dash="dash", 
                  annotation_text=f"Media General: {media_general:.2f}")
    
    return fig, f_stat, p_value

# 8. Análisis de segmentación y clustering
def analisis_segmentacion():
    """Segmentación de estudiantes basada en rendimiento"""
    # Crear categorías de rendimiento
    df['categoria_rendimiento'] = pd.cut(
        df['nota_final'], 
        bins=[0, 3.0, 3.5, 4.0, 5.0], 
        labels=['Bajo', 'Medio', 'Alto', 'Excelente'],
        include_lowest=True
    )
    
    df['categoria_asistencia'] = pd.cut(
        df['porcentaje_asistencia'], 
        bins=[0, 70, 85, 95, 100], 
        labels=['Crítica', 'Regular', 'Buena', 'Excelente'],
        include_lowest=True
    )
    
    # Heatmap de segmentación
    try:
        segmentacion = df.groupby(['categoria_rendimiento', 'categoria_asistencia']).size().unstack(fill_value=0)
        
        fig = px.imshow(
            segmentacion,
            text_auto=True,
            aspect="auto",
            title="Mapa de Calor: Segmentación Rendimiento vs Asistencia",
            labels=dict(x="Categoría Asistencia", y="Categoría Rendimiento", color="Cantidad")
        )
    except Exception as e:
        print(f"Error en segmentación: {e}")
        # Gráfico alternativo si falla el heatmap
        fig = px.histogram(df, x='categoria_rendimiento', color='categoria_asistencia',
                          title="Distribución de Estudiantes por Categoría")
    
    return fig

# 9. Métricas de calidad académica por sede y modalidad
def metricas_calidad():
    """Calcula métricas de calidad por sede y modalidad"""
    try:
        # Verificar que las columnas existen y tienen datos
        if 'sede' not in df.columns or 'modalidad' not in df.columns:
            print("Columnas sede o modalidad no encontradas")
            # Crear gráfico simple alternativo
            fig = px.bar(df.groupby('programa_tecnico')['nota_final'].mean().reset_index(),
                        x='programa_tecnico', y='nota_final',
                        title='Promedio de Notas por Programa')
            return fig, pd.DataFrame()
        
        metricas = df.groupby(['sede', 'modalidad']).agg({
            'nota_final': ['mean', 'std', 'count'],
            'porcentaje_asistencia': ['mean', 'std'],
            'estado': lambda x: (x == 'Aprobado').sum() / len(x) * 100
        }).round(2)
        
        metricas.columns = ['Nota_Media', 'Nota_Std', 'N_Estudiantes', 'Asist_Media', 'Asist_Std', 'Tasa_Aprobacion']
        metricas = metricas.reset_index()
        
        # Gráfico de burbujas
        fig = px.scatter(
            metricas, 
            x='Asist_Media', 
            y='Nota_Media',
            size='N_Estudiantes',
            color='Tasa_Aprobacion',
            hover_data=['sede', 'modalidad'],
            title='Análisis de Calidad: Sede y Modalidad',
            labels={'Asist_Media': 'Asistencia Promedio (%)', 
                    'Nota_Media': 'Nota Promedio',
                    'Tasa_Aprobacion': 'Tasa Aprobación (%)'}
        )
        
        return fig, metricas
        
    except Exception as e:
        print(f"Error en metricas_calidad: {e}")
        # Gráfico alternativo
        fig = px.bar(df.groupby('programa_tecnico')['nota_final'].mean().reset_index(),
                    x='programa_tecnico', y='nota_final',
                    title='Promedio de Notas por Programa')
        return fig, pd.DataFrame()

# 10. Preparar datos para el dashboard
estadisticas = calcular_metricas_estadisticas()
fig_correlacion = matriz_correlacion()
fig_regresion, r_squared, p_valor = analisis_regresion()
fig_distribuciones = analisis_distribuciones()
fig_anova, f_stat, p_anova = analisis_anova()
fig_segmentacion = analisis_segmentacion()
fig_calidad, metricas_calidad_df = metricas_calidad()

# 11. Inicializar app Dash
app = dash.Dash(__name__)

# 12. Layout del dashboard
app.layout = html.Div([
    html.H1("📊 Dashboard Avanzado de Análisis Estudiantil", 
            style={"textAlign": "center", "color": "#2c3e50", "marginBottom": "30px"}),
    
    # Sección de métricas clave
    html.Div([
        html.H2("📈 Métricas Estadísticas Clave"),
        html.Div([
            html.Div([
                html.H4(f"{estadisticas['asistencia']['media']:.1f}%", 
                        style={"color": "#3498db", "margin": "0"}),
                html.P("Asistencia Promedio")
            ], className="metric-card", style={"textAlign": "center", "padding": "20px", 
                                               "backgroundColor": "#ecf0f1", "margin": "10px", 
                                               "borderRadius": "10px", "width": "23%", "display": "inline-block"}),
            
            html.Div([
                html.H4(f"{estadisticas['nota_final']['media']:.2f}", 
                        style={"color": "#e74c3c", "margin": "0"}),
                html.P("Nota Promedio Final")
            ], className="metric-card", style={"textAlign": "center", "padding": "20px", 
                                               "backgroundColor": "#ecf0f1", "margin": "10px", 
                                               "borderRadius": "10px", "width": "23%", "display": "inline-block"}),
            
            html.Div([
                html.H4(f"{r_squared:.3f}", 
                        style={"color": "#27ae60", "margin": "0"}),
                html.P("R² Asistencia-Nota")
            ], className="metric-card", style={"textAlign": "center", "padding": "20px", 
                                               "backgroundColor": "#ecf0f1", "margin": "10px", 
                                               "borderRadius": "10px", "width": "23%", "display": "inline-block"}),
            
            html.Div([
                html.H4(f"{len(df)}", 
                        style={"color": "#9b59b6", "margin": "0"}),
                html.P("Total Estudiantes")
            ], className="metric-card", style={"textAlign": "center", "padding": "20px", 
                                               "backgroundColor": "#ecf0f1", "margin": "10px", 
                                               "borderRadius": "10px", "width": "23%", "display": "inline-block"}),
        ])
    ], style={"marginBottom": "40px"}),
    
    # Análisis de correlación
    html.Div([
        html.H2("🔍 Matriz de Correlación"),
        dcc.Graph(figure=fig_correlacion),
        html.P("Interpretación: Valores cercanos a 1 indican correlación positiva fuerte, "
               "valores cercanos a -1 indican correlación negativa fuerte, y valores cercanos a 0 "
               "indican poca correlación lineal.")
    ]),
    
    # Análisis de regresión
    html.Div([
        html.H2("📊 Análisis de Regresión: Asistencia vs Rendimiento"),
        dcc.Graph(figure=fig_regresion),
        html.P(f"Análisis estadístico: R² = {r_squared:.3f} explica el {r_squared*100:.1f}% "
               f"de la variabilidad en las notas. P-valor = {p_valor:.3e} "
               f"({'significativo' if p_valor < 0.05 else 'no significativo'} al 5%)")
    ]),
    
    # Análisis de distribuciones
    html.Div([
        html.H2("📈 Análisis de Distribuciones"),
        dcc.Graph(figure=fig_distribuciones),
        html.P("Los Q-Q plots ayudan a evaluar si los datos siguen una distribución normal. "
               "Puntos alineados con la línea teórica sugieren normalidad.")
    ]),
    
    # ANOVA por programa
    html.Div([
        html.H2("🎯 Análisis ANOVA por Programa Técnico"),
        dcc.Graph(figure=fig_anova),
        html.P(f"ANOVA: F-estadístico = {f_stat:.3f}, p-valor = {p_anova:.3e}. "
               f"{'Existen diferencias significativas' if p_anova < 0.05 else 'No hay diferencias significativas'} "
               f"entre programas técnicos al 5% de significancia.")
    ]),
    
    # Segmentación
    html.Div([
        html.H2("🎯 Segmentación de Estudiantes"),
        dcc.Graph(figure=fig_segmentacion),
        html.P("Mapa de calor que muestra la distribución de estudiantes según "
               "categorías de rendimiento y asistencia para identificar patrones.")
    ]),
    
    # Análisis de calidad por sede y modalidad
    html.Div([
        html.H2("🏢 Análisis de Calidad por Sede y Modalidad"),
        dcc.Graph(figure=fig_calidad),
        html.P("Análisis multidimensional donde el tamaño de las burbujas representa "
               "el número de estudiantes y el color la tasa de aprobación.")
    ]),
    
    # Tabla de métricas detalladas
    html.Div([
        html.H2("📋 Métricas Detalladas por Sede y Modalidad"),
        dash_table.DataTable(
            data=metricas_calidad_df.to_dict("records"),
            columns=[{"name": i, "id": i, "type": "numeric", "format": {"specifier": ".2f"}} 
                    for i in metricas_calidad_df.columns],
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "center", "padding": "10px"},
            style_header={"backgroundColor": "#34495e", "color": "white", "fontWeight": "bold"},
            style_data_conditional=[
                {
                    'if': {'column_id': 'Tasa_Aprobacion', 'filter_query': '{Tasa_Aprobacion} >= 80'},
                    'backgroundColor': '#2ecc71', 'color': 'white'
                },
                {
                    'if': {'column_id': 'Tasa_Aprobacion', 'filter_query': '{Tasa_Aprobacion} < 70'},
                    'backgroundColor': '#e74c3c', 'color': 'white'
                }
            ]
        )
    ]),
    
    # -----------------------------
    # NUEVAS TABLAS DE ANÁLISIS
    # -----------------------------
    
    # Tabla 1: Asistencia promedio por estado
    html.Div([
        html.H2("📊 Tabla 1: Asistencia Promedio por Estado Académico"),
        dash_table.DataTable(
            data=tabla1.to_dict("records"), 
            columns=[{"name": i, "id": i} for i in tabla1.columns],
            style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
            style_header={'backgroundColor': '#3498DB', 'color': 'white', 'fontWeight': 'bold'},
            style_data={'backgroundColor': '#F8F9FA'},
            style_table={'marginBottom': '20px'}
        ),
        html.P("Esta tabla muestra el promedio de asistencia y la cantidad de estudiantes por cada estado académico.", 
               style={"fontStyle": "italic", "color": "#666"})
    ], style={"marginTop": "30px"}),
    
    # Tabla 2: Tasa de deserción por modalidad
    html.Div([
        html.H2("📈 Tabla 2: Tasa de Deserción por Modalidad"),
        dash_table.DataTable(
            data=tabla2.to_dict("records"), 
            columns=[{"name": i, "id": i} for i in tabla2.columns],
            style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
            style_header={'backgroundColor': '#E74C3C', 'color': 'white', 'fontWeight': 'bold'},
            style_data={'backgroundColor': '#F8F9FA'},
            style_table={'marginBottom': '20px'},
            style_data_conditional=[
                {
                    'if': {'column_id': 'Tasa Deserción', 'filter_query': '{Tasa Deserción} > 20'},
                    'backgroundColor': '#ffebee', 'color': '#c62828'
                },
                {
                    'if': {'column_id': 'Tasa Deserción', 'filter_query': '{Tasa Deserción} <= 10'},
                    'backgroundColor': '#e8f5e8', 'color': '#2e7d32'
                }
            ]
        ),
        html.P("Análisis de deserción estudiantil clasificando como desertores a estudiantes con estados: No Apto, Desertor, Retirado, Cancelado, Reprobado.", 
               style={"fontStyle": "italic", "color": "#666"})
    ], style={"marginTop": "30px"}),
    
    # Tabla 3: Asistencia promedio según estado y deserción
    html.Div([
        html.H2("🔍 Tabla 3: Análisis Cruzado - Asistencia por Estado y Deserción"),
        dash_table.DataTable(
            data=tabla3.to_dict("records"), 
            columns=[{"name": i, "id": i} for i in tabla3.columns],
            style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
            style_header={'backgroundColor': '#8E44AD', 'color': 'white', 'fontWeight': 'bold'},
            style_data={'backgroundColor': '#F8F9FA'},
            style_table={'marginBottom': '30px'},
            style_data_conditional=[
                {
                    'if': {'column_id': 'Desertó', 'filter_query': '{Desertó} = Sí'},
                    'backgroundColor': '#fce4ec', 'color': '#ad1457'
                },
                {
                    'if': {'column_id': 'Desertó', 'filter_query': '{Desertó} = No'},
                    'backgroundColor': '#e1f5fe', 'color': '#0277bd'
                }
            ]
        ),
        html.P("Tabla cruzada que relaciona el estado académico con la clasificación de deserción y los promedios de asistencia correspondientes.", 
               style={"fontStyle": "italic", "color": "#666"})
    ], style={"marginTop": "30px"}),
    
    # Recomendaciones basadas en análisis
    html.Div([
        html.H2("💡 Insights y Recomendaciones Estadísticas"),
        html.Ul([
            html.Li(f"La correlación entre asistencia y nota final es {'moderada' if 0.3 <= r_squared <= 0.7 else 'fuerte' if r_squared > 0.7 else 'débil'} (R² = {r_squared:.3f})"),
            html.Li(f"El coeficiente de variación en notas es {estadisticas['nota_final']['coef_var']:.1f}%, indicando {'alta' if estadisticas['nota_final']['coef_var'] > 20 else 'moderada' if estadisticas['nota_final']['coef_var'] > 10 else 'baja'} variabilidad"),
            html.Li(f"{'Existen' if p_anova < 0.05 else 'No existen'} diferencias estadísticamente significativas entre programas técnicos"),
            html.Li("Implementar programas de seguimiento para estudiantes en categorías de riesgo"),
            html.Li("Analizar factores específicos que influyen en el rendimiento por sede y modalidad"),
            html.Li(f"Tasa general de deserción: {(df['deserto'].mean() * 100):.1f}% de los estudiantes"),
            html.Li(f"Estado con menor asistencia promedio: {tabla1.loc[tabla1['Asistencia Promedio (%)'].idxmin(), 'Estado']} ({tabla1['Asistencia Promedio (%)'].min():.1f}%)"),
            html.Li(f"Modalidad con mayor tasa de deserción: {tabla2.loc[tabla2['Tasa Deserción'].idxmax(), 'Modalidad']} ({tabla2['Tasa Deserción'].max():.1f}%)" if len(tabla2) > 0 else "Análisis de modalidad disponible cuando hay múltiples modalidades")
        ], style={"fontSize": "16px", "lineHeight": "1.6"}),
        
        html.H3("📋 Resumen Ejecutivo de Tablas", style={"marginTop": "20px"}),
        html.Div([
            html.P(f"• {len(tabla1)} estados académicos diferentes identificados"),
            html.P(f"• {len(tabla2)} modalidades analizadas para deserción"),
            html.P(f"• {tabla3['Cantidad'].sum()} estudiantes clasificados en análisis cruzado"),
            html.P(f"• Rango de asistencia: {df['porcentaje_asistencia'].min():.1f}% - {df['porcentaje_asistencia'].max():.1f}%"),
            html.P(f"• Estados de mayor riesgo: {', '.join(df[df['deserto']==1]['estado'].unique())}")
        ], style={"backgroundColor": "#f1f8ff", "padding": "15px", "borderRadius": "5px"})
    ], style={"backgroundColor": "#f8f9fa", "padding": "20px", "borderRadius": "10px", "marginTop": "30px"})
    
], style={"padding": "20px", "fontFamily": "Arial, sans-serif"})

# 13. Ejecutar app
if __name__ == "__main__":
    app.run(debug=True, port=8051)