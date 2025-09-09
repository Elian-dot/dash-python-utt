import sqlite3
import pandas as pd
import dash
from dash import dcc, html, dash_table
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go

# -----------------------------
# 1. Conectar a la base y cargar datos
# -----------------------------
conexion = sqlite3.connect("estudiantes.db")
df = pd.read_sql("SELECT * FROM estudiantes", conexion)
conexion.close()

# -----------------------------
# 2. Limpieza de columnas
# -----------------------------

# Renombrar para facilidad
df = df.rename(columns={
    "% Asistencia": "asistencia",
    "Estado": "estado",
    "Modalidad": "modalidad",
    "Nota Final": "nota_final"
})

# Convertir asistencia "92.5%" → 92.5
df["asistencia"] = df["asistencia"].astype(str).str.replace("%", "").astype(float)

# Crear variable deserción (ejemplo: desertó si asistencia < 50%)
df["deserto"] = df["asistencia"].apply(lambda x: 1 if x < 50 else 0)

# -----------------------------
# 3. Tablas de análisis
# -----------------------------

# Tabla 1: asistencia promedio por estado
tabla1 = df.groupby("estado")["asistencia"].agg(['mean', 'count']).round(2).reset_index()
tabla1.columns = ['Estado', 'Asistencia Promedio (%)', 'Cantidad Estudiantes']

# Tabla 2: tasa de deserción por modalidad
tabla2 = df.groupby("modalidad").agg({
    'deserto': ['mean', 'sum', 'count']
}).round(3).reset_index()
tabla2.columns = ['Modalidad', 'Tasa Deserción', 'Total Desertores', 'Total Estudiantes']
tabla2['Tasa Deserción'] = (tabla2['Tasa Deserción'] * 100).round(1)

# Tabla 3: asistencia promedio según estado y deserción
tabla3 = df.groupby(["estado", "deserto"])["asistencia"].agg(['mean', 'count']).round(2).reset_index()
tabla3.columns = ['Estado', 'Desertó', 'Asistencia Promedio (%)', 'Cantidad']
tabla3['Desertó'] = tabla3['Desertó'].map({0: 'No', 1: 'Sí'})

# Estadísticas generales
total_estudiantes = len(df)
tasa_desercion_general = (df['deserto'].mean() * 100).round(1)
asistencia_promedio = df['asistencia'].mean().round(1)

# -----------------------------
# 4. Gráficos mejorados
# -----------------------------

# Paleta de colores personalizada
colores_principales = ['#2E86C1', '#F39C12', '#E74C3C', '#27AE60', '#8E44AD']
colores_degradado = ['#EBF3FD', '#D5E8FC', '#B3D5F7', '#85C1F2', '#2E86C1']

# Gráfico 1: Boxplot mejorado
fig1 = px.box(df, x="estado", y="asistencia", points="outliers",
              title="📈 Distribución de Asistencia por Estado del Estudiante",
              labels={"estado": "Estado del Estudiante", "asistencia": "Porcentaje de Asistencia (%)"},
              color="estado",
              color_discrete_sequence=colores_principales)

fig1.update_layout(
    title_x=0.5,
    title_font_size=16,
    title_font_color='#2C3E50',
    plot_bgcolor='white',
    paper_bgcolor='#F8F9FA',
    font_family="Arial",
    font_size=12,
    showlegend=False,
    height=500
)
fig1.update_xaxes(title_font_size=14, tickfont_size=12)
fig1.update_yaxes(title_font_size=14, tickfont_size=12, gridcolor='#E5E5E5')

# Gráfico 2: Barra deserción mejorado con anotaciones
fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=tabla2['Modalidad'], 
    y=tabla2['Tasa Deserción'],
    text=[f'{val}%' for val in tabla2['Tasa Deserción']],
    textposition='outside',
    marker_color=colores_principales[:len(tabla2)],
    marker_line_color='white',
    marker_line_width=2
))

fig2.update_layout(
    title="📊 Tasa de Deserción por Modalidad de Estudio",
    title_x=0.5,
    title_font_size=16,
    title_font_color='#2C3E50',
    xaxis_title="Modalidad de Estudio",
    yaxis_title="Tasa de Deserción (%)",
    plot_bgcolor='white',
    paper_bgcolor='#F8F9FA',
    font_family="Arial",
    font_size=12,
    height=500
)
fig2.update_xaxes(title_font_size=14, tickfont_size=12)
fig2.update_yaxes(title_font_size=14, tickfont_size=12, gridcolor='#E5E5E5')

# Gráfico 3: Heatmap mejorado
pivot = df.groupby(["estado", "deserto"])["asistencia"].mean().reset_index()
pivot_table = pivot.pivot(index="estado", columns="deserto", values="asistencia")

z = pivot_table.values.round(1)
x = ["No Desertó", "Desertó"]
y = list(pivot_table.index)

fig3 = ff.create_annotated_heatmap(
    z, x=x, y=y, 
    colorscale='RdYlBu_r',
    annotation_text=z,
    showscale=True
)
fig3.update_layout(
    title="🔥 Mapa de Calor: Asistencia Promedio por Estado y Deserción",
    title_x=0.5,
    title_font_size=16,
    title_font_color='#2C3E50',
    plot_bgcolor='white',
    paper_bgcolor='#F8F9FA',
    font_family="Arial",
    height=500
)

# Gráfico 4: Nuevo - Distribución general de asistencia
fig4 = px.histogram(df, x="asistencia", nbins=20, 
                   title="📊 Distribución General de Asistencia",
                   labels={"asistencia": "Porcentaje de Asistencia (%)", "count": "Número de Estudiantes"},
                   color_discrete_sequence=['#3498DB'])

fig4.update_layout(
    title_x=0.5,
    title_font_size=16,
    title_font_color='#2C3E50',
    plot_bgcolor='white',
    paper_bgcolor='#F8F9FA',
    font_family="Arial",
    font_size=12,
    height=400
)
fig4.update_xaxes(title_font_size=14, tickfont_size=12)
fig4.update_yaxes(title_font_size=14, tickfont_size=12, gridcolor='#E5E5E5')

# -----------------------------
# 5. App Dash mejorada
# -----------------------------
app = dash.Dash(__name__)

# Estilos CSS mejorados
estilos_titulo = {
    'textAlign': 'center',
    'color': '#2C3E50',
    'fontFamily': 'Arial, sans-serif',
    'marginBottom': '30px',
    'fontSize': '36px',
    'fontWeight': 'bold'
}

estilos_subtitulo = {
    'color': '#34495E',
    'fontFamily': 'Arial, sans-serif',
    'marginTop': '40px',
    'marginBottom': '20px',
    'fontSize': '24px',
    'fontWeight': 'bold',
    'borderBottom': '3px solid #3498DB',
    'paddingBottom': '10px'
}

estilos_tabla = {
    'fontFamily': 'Arial, sans-serif',
    'fontSize': '14px',
    'marginBottom': '30px'
}

estilos_card = {
    'backgroundColor': '#EBF3FD',
    'padding': '20px',
    'borderRadius': '10px',
    'margin': '10px',
    'boxShadow': '0 4px 6px rgba(0, 0, 0, 0.1)',
    'textAlign': 'center'
}

estilos_container = {
    'backgroundColor': '#F8F9FA',
    'padding': '30px',
    'minHeight': '100vh'
}

app.layout = html.Div([
    # Header
    html.Div([
        html.H1("Dashboard de Análisis de Estudiantes", style=estilos_titulo),
        
        # Tarjetas de resumen
        html.Div([
            html.Div([
                html.H3(f"{total_estudiantes}", style={'color': '#2E86C1', 'fontSize': '32px', 'margin': '0'}),
                html.P("Total Estudiantes", style={'color': '#7F8C8D', 'margin': '5px 0'})
            ], style=estilos_card, className="four columns"),
            
            html.Div([
                html.H3(f"{tasa_desercion_general}%", style={'color': '#E74C3C', 'fontSize': '32px', 'margin': '0'}),
                html.P("Tasa de Deserción", style={'color': '#7F8C8D', 'margin': '5px 0'})
            ], style=estilos_card, className="four columns"),
            
            html.Div([
                html.H3(f"{asistencia_promedio}%", style={'color': '#27AE60', 'fontSize': '32px', 'margin': '0'}),
                html.P("Asistencia Promedio", style={'color': '#7F8C8D', 'margin': '5px 0'})
            ], style=estilos_card, className="four columns"),
        ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': '40px'}),
    ]),

    # Sección de Tablas
    html.H2("📋 Análisis Detallado por Categorías", style=estilos_subtitulo),
    
    html.Div([
        html.Div([
            html.H4("Rendimiento por Estado", style={'color': '#2C3E50', 'marginBottom': '15px'}),
            dash_table.DataTable(
                data=tabla1.to_dict("records"), 
                columns=[{"name": i, "id": i} for i in tabla1.columns],
                style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
                style_header={'backgroundColor': '#3498DB', 'color': 'white', 'fontWeight': 'bold'},
                style_data={'backgroundColor': '#F8F9FA'},
                style_table={'marginBottom': '20px'}
            )
        ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
        
        html.Div([
            html.H4("Deserción por Modalidad", style={'color': '#2C3E50', 'marginBottom': '15px'}),
            dash_table.DataTable(
                data=tabla2.to_dict("records"), 
                columns=[{"name": i, "id": i} for i in tabla2.columns],
                style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
                style_header={'backgroundColor': '#E74C3C', 'color': 'white', 'fontWeight': 'bold'},
                style_data={'backgroundColor': '#F8F9FA'},
                style_table={'marginBottom': '20px'}
            )
        ], style={'width': '48%', 'float': 'right', 'display': 'inline-block', 'verticalAlign': 'top'})
    ]),
    
    html.Div([
        html.H4("Análisis Cruzado: Estado vs Deserción", style={'color': '#2C3E50', 'marginBottom': '15px'}),
        dash_table.DataTable(
            data=tabla3.to_dict("records"), 
            columns=[{"name": i, "id": i} for i in tabla3.columns],
            style_cell={'textAlign': 'center', 'fontFamily': 'Arial'},
            style_header={'backgroundColor': '#8E44AD', 'color': 'white', 'fontWeight': 'bold'},
            style_data={'backgroundColor': '#F8F9FA'},
            style_table={'marginBottom': '30px'}
        )
    ], style={'clear': 'both', 'marginTop': '20px'}),

    # Sección de Gráficos
    html.H2("📊 Visualizaciones Interactivas", style=estilos_subtitulo),
    
    html.Div([
        dcc.Graph(figure=fig1),
        dcc.Graph(figure=fig4)
    ], style={'width': '100%'}),
    
    html.Div([
        html.Div([
            dcc.Graph(figure=fig2)
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(figure=fig3)
        ], style={'width': '50%', 'display': 'inline-block'})
    ])
    
], style=estilos_container)

if __name__ == "__main__":
    app.run(debug=True)