import dash
from dash import dcc, html
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Generar datos simulados basados en la estructura del código original
def generar_datos_estudiantes():
    """
    Genera datos simulados de estudiantes para demostrar la funcionalidad
    de la matriz de correlación
    """
    np.random.seed(42)  # Para reproducibilidad
    n_estudiantes = 500
    
    # Generar datos con correlaciones realistas
    asistencia = np.random.normal(85, 15, n_estudiantes)  # Media 85%, std 15%
    asistencia = np.clip(asistencia, 0, 100)  # Limitar entre 0-100%
    
    # Nota 1: correlacionada con asistencia + ruido
    nota1 = 2.0 + (asistencia / 100) * 2.5 + np.random.normal(0, 0.4, n_estudiantes)
    nota1 = np.clip(nota1, 0, 5)
    
    # Nota 2: correlacionada con nota1 + ruido adicional
    nota2 = nota1 + np.random.normal(0, 0.3, n_estudiantes)
    nota2 = np.clip(nota2, 0, 5)
    
    # Nota final: promedio de nota1 y nota2 con ligero ruido
    nota_final = (nota1 + nota2) / 2 + np.random.normal(0, 0.1, n_estudiantes)
    nota_final = np.clip(nota_final, 0, 5)
    
    # Horas totales: correlacionada inversamente con deserción
    horas_totales = np.random.normal(60, 20, n_estudiantes)
    horas_totales = np.clip(horas_totales, 10, 120)
    
    # Crear DataFrame
    df = pd.DataFrame({
        'porcentaje_asistencia': asistencia,
        'nota1': nota1,
        'nota2': nota2,
        'nota_final': nota_final,
        'horas_totales': horas_totales
    })
    
    return df

def crear_matriz_correlacion():
    """
    Crea la matriz de correlación utilizando Plotly
    """
    # Generar datos
    df = generar_datos_estudiantes()
    
    # Calcular matriz de correlación
    columnas_numericas = ['porcentaje_asistencia', 'nota1', 'nota2', 'nota_final', 'horas_totales']
    matriz_corr = df[columnas_numericas].corr()
    
    # Crear labels más legibles
    labels_legibles = {
        'porcentaje_asistencia': 'Asistencia (%)',
        'nota1': 'Nota 1',
        'nota2': 'Nota 2', 
        'nota_final': 'Nota Final',
        'horas_totales': 'Horas Totales'
    }
    
    # Renombrar índices y columnas
    matriz_corr.index = [labels_legibles[col] for col in matriz_corr.index]
    matriz_corr.columns = [labels_legibles[col] for col in matriz_corr.columns]
    
    # Crear heatmap
    fig = px.imshow(
        matriz_corr,
        text_auto='.3f',  # Mostrar 3 decimales
        aspect="auto",
        color_continuous_scale='RdBu_r',  # Escala rojo-azul invertida
        range_color=[-1, 1],  # Rango fijo para correlaciones
        title="Matriz de Correlación - Variables Académicas"
    )
    
    # Personalizar diseño
    fig.update_layout(
        title={
            'text': "📊 Matriz de Correlación - Variables Académicas",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': '#2c3e50'}
        },
        xaxis_title="Variables",
        yaxis_title="Variables",
        font=dict(size=12),
        height=600,
        width=700,
        plot_bgcolor='white',
        paper_bgcolor='#f8f9fa'
    )
    
    # Personalizar colorbar
    fig.update_coloraxes(
        colorbar=dict(
            title="Coeficiente de Correlación",
            tickmode="linear",
            tick0=-1,
            dtick=0.2,
            len=0.7
        )
    )
    
    return fig, df, matriz_corr

# Crear la aplicación Dash
app = dash.Dash(__name__)

# Generar la figura y datos
fig_correlacion, df_datos, matriz_corr = crear_matriz_correlacion()

# Calcular estadísticas descriptivas
estadisticas = {
    'n_estudiantes': len(df_datos),
    'n_variables': len(df_datos.columns),
    'correlacion_mas_fuerte': matriz_corr.abs().unstack().sort_values(ascending=False).iloc[len(matriz_corr)],  # Excluir diagonal
    'asistencia_promedio': df_datos['porcentaje_asistencia'].mean(),
    'nota_promedio': df_datos['nota_final'].mean()
}

# Layout de la aplicación
app.layout = html.Div([
    # Header principal
    html.Div([
        html.H1([
            "📊 Matriz de Correlación - Análisis Estudiantil"
        ], style={
            'textAlign': 'center',
            'color': '#2c3e50',
            'marginBottom': '10px',
            'fontSize': '28px'
        }),
        
        html.P([
            "Análisis de correlaciones entre variables académicas clave para identificar ",
            "relaciones significativas en el rendimiento estudiantil usando coeficiente de Pearson."
        ], style={
            'textAlign': 'center',
            'color': '#7f8c8d',
            'fontSize': '16px',
            'maxWidth': '800px',
            'margin': '0 auto 30px auto',
            'lineHeight': '1.5'
        })
    ]),
    
    # Tarjetas de métricas
    html.Div([
        html.Div([
            html.H3(f"{estadisticas['n_estudiantes']}", 
                   style={'color': '#3498db', 'margin': '0', 'fontSize': '24px'}),
            html.P("Estudiantes Analizados", style={'margin': '5px 0'})
        ], style={
            'textAlign': 'center',
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '10px',
            'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
            'width': '18%',
            'display': 'inline-block',
            'margin': '1%'
        }),
        
        html.Div([
            html.H3(f"{estadisticas['n_variables']}", 
                   style={'color': '#e74c3c', 'margin': '0', 'fontSize': '24px'}),
            html.P("Variables Académicas", style={'margin': '5px 0'})
        ], style={
            'textAlign': 'center',
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '10px',
            'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
            'width': '18%',
            'display': 'inline-block',
            'margin': '1%'
        }),
        
        html.Div([
            html.H3(f"{estadisticas['correlacion_mas_fuerte']:.3f}", 
                   style={'color': '#27ae60', 'margin': '0', 'fontSize': '24px'}),
            html.P("Correlación Más Fuerte", style={'margin': '5px 0'})
        ], style={
            'textAlign': 'center',
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '10px',
            'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
            'width': '18%',
            'display': 'inline-block',
            'margin': '1%'
        }),
        
        html.Div([
            html.H3(f"{estadisticas['asistencia_promedio']:.1f}%", 
                   style={'color': '#9b59b6', 'margin': '0', 'fontSize': '24px'}),
            html.P("Asistencia Promedio", style={'margin': '5px 0'})
        ], style={
            'textAlign': 'center',
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '10px',
            'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
            'width': '18%',
            'display': 'inline-block',
            'margin': '1%'
        }),
        
        html.Div([
            html.H3(f"{estadisticas['nota_promedio']:.2f}", 
                   style={'color': '#f39c12', 'margin': '0', 'fontSize': '24px'}),
            html.P("Nota Promedio", style={'margin': '5px 0'})
        ], style={
            'textAlign': 'center',
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '10px',
            'boxShadow': '0 2px 10px rgba(0,0,0,0.1)',
            'width': '18%',
            'display': 'inline-block',
            'margin': '1%'
        })
    ], style={'textAlign': 'center', 'marginBottom': '30px'}),
    
    # Gráfica principal
    html.Div([
        dcc.Graph(
            figure=fig_correlacion,
            style={'height': '600px'}
        )
    ], style={
        'backgroundColor': 'white',
        'borderRadius': '10px',
        'padding': '20px',
        'boxShadow': '0 4px 15px rgba(0,0,0,0.1)',
        'marginBottom': '30px'
    }),
    
    # Sección de interpretación
    html.Div([
        html.H3("💡 Interpretación de la Matriz de Correlación", 
               style={'color': '#2c3e50', 'marginBottom': '20px'}),
        
        html.Div([
            html.H4("🔍 Cómo leer la matriz:", style={'color': '#34495e', 'marginBottom': '15px'}),
            html.Ul([
                html.Li([
                    html.Strong("Valores cercanos a +1: "), 
                    "Correlación positiva fuerte (cuando una variable aumenta, la otra también aumenta)"
                ]),
                html.Li([
                    html.Strong("Valores cercanos a -1: "), 
                    "Correlación negativa fuerte (cuando una variable aumenta, la otra disminuye)"
                ]),
                html.Li([
                    html.Strong("Valores cercanos a 0: "), 
                    "Poca o ninguna correlación lineal entre las variables"
                ])
            ], style={'marginLeft': '20px', 'lineHeight': '1.8'})
        ], style={'marginBottom': '25px'}),
        
        html.Div([
            html.H4("🎨 Escala de colores:", style={'color': '#34495e', 'marginBottom': '10px'}),
            html.Div([
                html.Span("🔴 Rojo intenso: Correlación negativa fuerte (-1)", 
                         style={'marginRight': '30px', 'fontSize': '14px'}),
                html.Span("⚪ Blanco: Sin correlación (0)", 
                         style={'marginRight': '30px', 'fontSize': '14px'}),
                html.Span("🔵 Azul intenso: Correlación positiva fuerte (+1)", 
                         style={'fontSize': '14px'})
            ])
        ], style={
            'backgroundColor': '#ecf0f1',
            'padding': '15px',
            'borderRadius': '8px',
            'marginBottom': '25px'
        })
    ], style={
        'backgroundColor': 'white',
        'borderRadius': '10px',
        'padding': '25px',
        'boxShadow': '0 4px 15px rgba(0,0,0,0.1)',
        'marginBottom': '20px'
    }),
    
    # Insights profesionales
    html.Div([
        html.H4("🎯 Insights Profesionales", style={'color': '#27ae60', 'marginBottom': '15px'}),
        html.Ul([
            html.Li("Las notas (Nota 1, Nota 2, Nota Final) típicamente muestran correlaciones fuertes y positivas entre sí"),
            html.Li("La asistencia suele correlacionarse positivamente con el rendimiento académico"),
            html.Li("Identificar correlaciones ayuda a detectar variables predictoras del éxito estudiantil"),
            html.Li("Correlaciones muy altas (>0.9) pueden indicar multicolinealidad en modelos predictivos"),
            html.Li("Esta matriz es fundamental para selección de características en machine learning")
        ], style={'lineHeight': '1.8', 'color': '#2c3e50'})
    ], style={
        'backgroundColor': '#e8f6f3',
        'borderLeft': '5px solid #27ae60',
        'padding': '20px',
        'borderRadius': '0 10px 10px 0',
        'marginBottom': '20px'
    }),
    
    # Footer técnico
    html.Div([
        html.P([
            "📚 ", html.Strong("Método utilizado: "), "Coeficiente de correlación de Pearson | ",
            "🔧 ", html.Strong("Tecnologías: "), "Python, Pandas, Plotly, Dash | ",
            "📊 ", html.Strong("Datos: "), f"{len(df_datos)} registros simulados"
        ], style={
            'textAlign': 'center',
            'color': '#7f8c8d',
            'fontSize': '14px',
            'margin': '20px 0'
        })
    ])
    
], style={
    'fontFamily': 'Arial, sans-serif',
    'padding': '20px',
    'backgroundColor': '#f8f9fa',
    'minHeight': '100vh'
})

# Ejecutar la aplicación
if __name__ == '__main__':
    app.run(debug=True, port=8052)