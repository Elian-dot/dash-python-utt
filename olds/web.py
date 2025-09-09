import sqlite3
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, dash_table, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from scipy import stats
import seaborn as sns

# 1. Conectar a la BD y leer los datos
conexion = sqlite3.connect("estudiantes.db")
df = pd.read_sql("SELECT * FROM estudiantes", conexion)
conexion.close()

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
# Limpiar porcentaje_asistencia (remover % y convertir a float)
df['porcentaje_asistencia'] = df['porcentaje_asistencia'].astype(str).str.replace('%', '').str.replace(',', '.').astype(float)

# Convertir otras columnas numéricas
for col in ['horas_totales', 'nota1', 'nota2', 'nota_final']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Eliminar filas con valores nulos en columnas críticas
df = df.dropna(subset=['porcentaje_asistencia', 'nota_final'])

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
    try:
        variables_numericas = ['horas_totales', 'porcentaje_asistencia', 'nota1', 'nota2', 'nota_final']
        # Crear una copia y llenar valores nulos antes del cálculo de correlación
        df_corr = df[variables_numericas].copy()
        df_corr = df_corr.fillna(df_corr.median())
        corr_matrix = df_corr.corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Matriz de Correlación - Variables Académicas",
            color_continuous_scale='RdBu_r'
        )
        fig.update_layout(height=500)
        return fig
    except Exception as e:
        print(f"Error en matriz_correlacion: {e}")
        fig = px.imshow([[0]], title="Error en matriz de correlación")
        return fig

# 5. Análisis de regresión y tendencias
def analisis_regresion():
    """Análisis de regresión entre asistencia y nota final"""
    try:
        # Crear una copia del dataframe y limpiar valores nulos para el gráfico
        df_clean = df.copy()
        
        # Llenar valores nulos en horas_totales con la mediana
        horas_median = df_clean['horas_totales'].median()
        if pd.isna(horas_median):
            horas_median = 40  # Valor por defecto si todos son NaN
        df_clean['horas_totales'] = df_clean['horas_totales'].fillna(horas_median)
        
        # Eliminar filas con valores nulos en variables críticas
        df_clean = df_clean.dropna(subset=['porcentaje_asistencia', 'nota_final', 'programa_tecnico'])
        
        # Verificar que hay datos suficientes
        if len(df_clean) == 0:
            # Crear gráfico vacío si no hay datos
            fig = px.scatter(title="No hay datos suficientes para el análisis de regresión")
            return fig, 0, 1
        
        # Asegurar que size values son válidos (no NaN y > 0)
        df_clean['horas_totales'] = df_clean['horas_totales'].clip(lower=1)  # Mínimo 1 para el tamaño
        
        # Crear scatter plot sin trendline si statsmodels no está disponible
        try:
            fig = px.scatter(
                df_clean, 
                x='porcentaje_asistencia', 
                y='nota_final',
                color='programa_tecnico',
                size='horas_totales',
                hover_data=['modalidad', 'sede'],
                title='Relación Asistencia vs Nota Final por Programa',
                trendline="ols"
            )
        except:
            # Si falla con trendline, crear sin él
            fig = px.scatter(
                df_clean, 
                x='porcentaje_asistencia', 
                y='nota_final',
                color='programa_tecnico',
                size='horas_totales',
                hover_data=['modalidad', 'sede'],
                title='Relación Asistencia vs Nota Final por Programa (Sin línea de tendencia)'
            )
        
        # Calcular R² para el análisis global usando datos limpios
        valid_data = df.dropna(subset=['porcentaje_asistencia', 'nota_final'])
        if len(valid_data) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                valid_data['porcentaje_asistencia'], valid_data['nota_final']
            )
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
    
    except Exception as e:
        print(f"Error en analisis_regresion: {e}")
        fig = px.scatter(title="Error en análisis de regresión")
        return fig, 0, 1

# 6. Análisis de distribuciones con pruebas de normalidad
def analisis_distribuciones():
    """Análisis de distribuciones con pruebas estadísticas"""
    try:
        # Verificar que hay datos válidos
        data_asistencia = df['porcentaje_asistencia'].dropna()
        data_nota = df['nota_final'].dropna()
        
        if len(data_asistencia) == 0 or len(data_nota) == 0:
            fig = make_subplots(rows=1, cols=1)
            fig.add_annotation(text="No hay datos suficientes", xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Distribución Asistencia', 'Distribución Nota Final',
                           'Q-Q Plot Asistencia', 'Q-Q Plot Nota Final'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Histogramas con curvas de densidad
        fig.add_trace(
            go.Histogram(x=data_asistencia, name='Asistencia', 
                        histnorm='probability density', opacity=0.7),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Histogram(x=data_nota, name='Nota Final', 
                        histnorm='probability density', opacity=0.7),
            row=1, col=2
        )
        
        # Q-Q plots para pruebas de normalidad
        from scipy.stats import probplot
        
        # Q-Q plot para asistencia
        if len(data_asistencia) > 1:
            qq_asist = probplot(data_asistencia, dist="norm")
            fig.add_trace(
                go.Scatter(x=qq_asist[0][0], y=qq_asist[0][1], mode='markers', name='QQ Asistencia'),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=qq_asist[0][0], y=qq_asist[1][1] + qq_asist[1][0] * qq_asist[0][0], 
                          mode='lines', name='Línea teórica'),
                row=2, col=1
            )
        
        # Q-Q plot para nota final
        if len(data_nota) > 1:
            qq_nota = probplot(data_nota, dist="norm")
            fig.add_trace(
                go.Scatter(x=qq_nota[0][0], y=qq_nota[0][1], mode='markers', name='QQ Nota Final'),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(x=qq_nota[0][0], y=qq_nota[1][1] + qq_nota[1][0] * qq_nota[0][0], 
                          mode='lines', name='Línea teórica'),
                row=2, col=2
            )
        
        fig.update_layout(height=800, title_text="Análisis de Distribuciones y Normalidad")
        return fig
    
    except Exception as e:
        print(f"Error en analisis_distribuciones: {e}")
        fig = make_subplots(rows=1, cols=1)
        fig.add_annotation(text="Error en análisis de distribuciones", xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

# 7. Análisis ANOVA por programa técnico
def analisis_anova():
    """Análisis ANOVA para comparar medias entre programas"""
    try:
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
    
    except Exception as e:
        print(f"Error en analisis_anova: {e}")
        fig = px.box(title="Error en análisis ANOVA")
        return fig, 0, 1

# 8. Análisis de segmentación y clustering
def analisis_segmentacion():
    """Segmentación de estudiantes basada en rendimiento"""
    try:
        # Crear categorías de rendimiento
        df_temp = df.copy()
        
        # Verificar que hay datos válidos
        df_temp = df_temp.dropna(subset=['nota_final', 'porcentaje_asistencia'])
        
        if len(df_temp) == 0:
            fig = px.imshow([[0]], title="No hay datos suficientes para segmentación")
            return fig
        
        df_temp['categoria_rendimiento'] = pd.cut(
            df_temp['nota_final'], 
            bins=[0, 3.0, 3.5, 4.0, 5.0], 
            labels=['Bajo', 'Medio', 'Alto', 'Excelente']
        )
        
        df_temp['categoria_asistencia'] = pd.cut(
            df_temp['porcentaje_asistencia'], 
            bins=[0, 70, 85, 95, 100], 
            labels=['Crítica', 'Regular', 'Buena', 'Excelente']
        )
        
        # Heatmap de segmentación
        segmentacion = df_temp.groupby(['categoria_rendimiento', 'categoria_asistencia']).size().unstack(fill_value=0)
        
        if segmentacion.empty:
            fig = px.imshow([[0]], title="No hay datos suficientes para segmentación")
            return fig
        
        fig = px.imshow(
            segmentacion,
            text_auto=True,
            aspect="auto",
            title="Mapa de Calor: Segmentación Rendimiento vs Asistencia",
            labels=dict(x="Categoría Asistencia", y="Categoría Rendimiento", color="Cantidad")
        )
        
        return fig
    
    except Exception as e:
        print(f"Error en analisis_segmentacion: {e}")
        fig = px.imshow([[0]], title="Error en análisis de segmentación")
        return fig

# 9. Métricas de calidad académica por sede y modalidad
def metricas_calidad():
    """Calcula métricas de calidad por sede y modalidad"""
    try:
        # Limpiar datos antes del agrupamiento
        df_clean = df.dropna(subset=['sede', 'modalidad', 'nota_final', 'porcentaje_asistencia', 'estado'])
        
        if len(df_clean) == 0:
            # Crear DataFrame vacío con columnas esperadas
            metricas = pd.DataFrame(columns=['sede', 'modalidad', 'Nota_Media', 'Nota_Std', 'N_Estudiantes', 'Asist_Media', 'Asist_Std', 'Tasa_Aprobacion'])
            fig = px.scatter(title="No hay datos suficientes para análisis de calidad")
            return fig, metricas
        
        metricas = df_clean.groupby(['sede', 'modalidad']).agg({
            'nota_final': ['mean', 'std', 'count'],
            'porcentaje_asistencia': ['mean', 'std'],
            'estado': lambda x: (x == 'APROBADO').sum() / len(x) * 100 if len(x) > 0 else 0
        }).round(2)
        
        metricas.columns = ['Nota_Media', 'Nota_Std', 'N_Estudiantes', 'Asist_Media', 'Asist_Std', 'Tasa_Aprobacion']
        metricas = metricas.reset_index()
        
        # Llenar valores NaN en desviación estándar (cuando solo hay un estudiante)
        metricas['Nota_Std'] = metricas['Nota_Std'].fillna(0)
        metricas['Asist_Std'] = metricas['Asist_Std'].fillna(0)
        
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
        metricas = pd.DataFrame(columns=['sede', 'modalidad', 'Nota_Media', 'Nota_Std', 'N_Estudiantes', 'Asist_Media', 'Asist_Std', 'Tasa_Aprobacion'])
        fig = px.scatter(title="Error en análisis de calidad")
        return fig, metricas

# 10. Preparar datos para el dashboard
# Inicializar valores por defecto
estadisticas = {
    'asistencia': {'media': 0, 'mediana': 0, 'desv_std': 0, 'coef_var': 0},
    'nota_final': {'media': 0, 'mediana': 0, 'desv_std': 0, 'coef_var': 0, 'percentil_25': 0, 'percentil_75': 0}
}
fig_correlacion = px.imshow([[0]], title="Error en matriz de correlación")
fig_regresion = px.scatter(title="Error en análisis de regresión")
r_squared, p_valor = 0, 1
fig_distribuciones = px.scatter(title="Error en análisis de distribuciones")
fig_anova = px.box(title="Error en análisis ANOVA")
f_stat, p_anova = 0, 1
fig_segmentacion = px.imshow([[0]], title="Error en segmentación")
fig_calidad = px.scatter(title="Error en análisis de calidad")
metricas_calidad_df = pd.DataFrame(columns=['sede', 'modalidad', 'Nota_Media', 'Nota_Std', 'N_Estudiantes', 'Asist_Media', 'Asist_Std', 'Tasa_Aprobacion'])

# Intentar calcular todos los análisis
try:
    print("Calculando métricas estadísticas...")
    estadisticas = calcular_metricas_estadisticas()
    
    print("Generando matriz de correlación...")
    fig_correlacion = matriz_correlacion()
    
    print("Realizando análisis de regresión...")
    fig_regresion, r_squared, p_valor = analisis_regresion()
    
    print("Analizando distribuciones...")
    fig_distribuciones = analisis_distribuciones()
    
    print("Realizando análisis ANOVA...")
    fig_anova, f_stat, p_anova = analisis_anova()
    
    print("Generando segmentación...")
    fig_segmentacion = analisis_segmentacion()
    
    print("Calculando métricas de calidad...")
    fig_calidad, metricas_calidad_df = metricas_calidad()
    
    print("Todos los análisis completados exitosamente!")
    
except Exception as e:
    print(f"Error en preparación de datos: {e}")
    print("Usando valores por defecto...")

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
            data=metricas_calidad_df.to_dict("records") if not metricas_calidad_df.empty else [],
            columns=[{"name": i, "id": i, "type": "numeric", "format": {"specifier": ".2f"}} 
                    for i in metricas_calidad_df.columns] if not metricas_calidad_df.empty else [],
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
    
    # Recomendaciones basadas en análisis
    html.Div([
        html.H2("💡 Insights y Recomendaciones Estadísticas"),
        html.Ul([
            html.Li(f"La correlación entre asistencia y nota final es {'moderada' if 0.3 <= r_squared <= 0.7 else 'fuerte' if r_squared > 0.7 else 'débil'} (R² = {r_squared:.3f})"),
            html.Li(f"El coeficiente de variación en notas es {estadisticas['nota_final']['coef_var']:.1f}%, indicando {'alta' if estadisticas['nota_final']['coef_var'] > 20 else 'moderada' if estadisticas['nota_final']['coef_var'] > 10 else 'baja'} variabilidad"),
            html.Li(f"{'Existen' if p_anova < 0.05 else 'No existen'} diferencias estadísticamente significativas entre programas técnicos"),
            html.Li("Implementar programas de seguimiento para estudiantes en categorías de riesgo"),
            html.Li("Analizar factores específicos que influyen en el rendimiento por sede y modalidad")
        ], style={"fontSize": "16px", "lineHeight": "1.6"})
    ], style={"backgroundColor": "#f8f9fa", "padding": "20px", "borderRadius": "10px", "marginTop": "30px"})
    
], style={"padding": "20px", "fontFamily": "Arial, sans-serif"})

# 13. Ejecutar app
if __name__ == "__main__":
    app.run(debug=True, port=8051)