import sqlite3
import pandas as pd
import dash
from dash import dcc, html, dash_table
import plotly.express as px
import plotly.figure_factory as ff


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

# Tabla 1: asistencia promedio por aprobación
tabla1 = df.groupby("aprobado")["asistencia"].mean().reset_index()

# Tabla 2: tasa de deserción por modalidad
tabla2 = df.groupby("modalidad")["deserto"].mean().reset_index()

# Tabla 3: asistencia promedio según aprobación y deserción
tabla3 = df.groupby(["aprobado", "deserto"])["asistencia"].mean().reset_index()

# Gráfico 1: Boxplot asistencia vs aprobación
fig1 = px.box(df, x="aprobado", y="asistencia", points="all",
              title="Asistencia vs Aprobación",
              labels={"aprobado":"Aprobado (0=No, 1=Sí)", "asistencia":"% Asistencia"})

# Gráfico 2: Barra deserción por modalidad
fig2 = px.bar(tabla2, x="modalidad", y="deserto",
              title="Tasa de Deserción por Modalidad",
              labels={"deserto":"Proporción de Deserción"})

# Gráfico 3: Heatmap asistencia promedio según aprobación y deserción
z = tabla3.pivot(index="aprobado", columns="deserto", values="asistencia").values
x = ["No Desertó (0)", "Desertó (1)"]
y = ["No Aprobado (0)", "Aprobado (1)"]
fig3 = ff.create_annotated_heatmap(z, x=x, y=y, colorscale="Blues")
fig3.update_layout(title="Asistencia promedio según aprobación y deserción")

# 3. Limpieza de datos numéricos

# Función para convertir asistencia en formato "155/159" a porcentaje
def convertir_asistencia(valor):
    if isinstance(valor, str) and "/" in valor:
        try:
            num, den = valor.split("/")
            return (int(num) / int(den)) * 100
        except:
            return None
    try:
        return float(valor)
    except:
        return None

df["porcentaje_asistencia"] = df["porcentaje_asistencia"].apply(convertir_asistencia)

# Convertir a numérico las columnas de interés
cols_numericas = ["horas_totales", "nota1", "nota2", "nota_final"]
df[cols_numericas] = df[cols_numericas].apply(pd.to_numeric, errors="coerce")

# 4. Inicializar app Dash
app = dash.Dash(__name__)

# 5. Tablas y gráficas relevantes

# Tabla interactiva
tabla_estudiantes = dash_table.DataTable(
    data=df.to_dict("records"),
    columns=[{"name": i, "id": i} for i in df.columns],
    page_size=10,
    filter_action="native",
    sort_action="native",
    style_table={"overflowX": "auto"},
    style_cell={"textAlign": "center", "padding": "5px"},
    style_header={"backgroundColor": "lightgrey", "fontWeight": "bold"}
)

# Distribución de asistencia
grafico_asistencia = px.histogram(
    df, x="porcentaje_asistencia", nbins=10,
    title="Distribución de Asistencia (%)"
)

# Distribución de notas
grafico_notas = px.box(
    df, y=["nota1", "nota2", "nota_final"],
    title="Distribución de Notas"
)

# Estados académicos
grafico_estado = px.pie(
    df, names="estado", title="Estados Académicos"
)

# Promedio de notas por programa técnico
grafico_promedios = df.groupby("programa_tecnico")[["nota1","nota2","nota_final"]].mean().reset_index()
grafico_promedios_fig = px.bar(
    grafico_promedios, x="programa_tecnico",
    y=["nota1","nota2","nota_final"],
    barmode="group",
    title="Promedio de Notas por Programa Técnico"
)

# --- Gráficas avanzadas ---

# 1. Heatmap de correlación
corr = df[["horas_totales", "porcentaje_asistencia", "nota1", "nota2", "nota_final"]].corr()
heatmap_corr = ff.create_annotated_heatmap(
    z=corr.values,
    x=list(corr.columns),
    y=list(corr.index),
    colorscale="Viridis",
    showscale=True
)

# 2. Dispersión Asistencia vs Nota Final con línea de tendencia
grafico_dispersion_asistencia = px.scatter(
    df, x="porcentaje_asistencia", y="nota_final",
    trendline="ols",
    title="Relación Asistencia (%) vs Nota Final"
)

# 5. FacetGrid-like: Asistencia vs Nota Final por Modalidad
grafico_facet = px.scatter(
    df, x="porcentaje_asistencia", y="nota_final",
    facet_col="modalidad", color="estado",
    title="Relación Asistencia vs Nota Final segmentada por Modalidad"
)

df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

# 6. Layout del dashboard
app.layout = html.Div([
    html.H1("📊 Dashboard de Estudiantes", style={"textAlign": "center"}),

    html.H2("Tabla de Estudiantes"),
    tabla_estudiantes,

    html.H2("Distribución de Asistencia"),
    dcc.Graph(figure=grafico_asistencia),

    html.H2("Distribución de Notas"),
    dcc.Graph(figure=grafico_notas),

    html.H2("Promedio de Notas por Programa Técnico"),
    dcc.Graph(figure=grafico_promedios_fig),

    html.H2("Estados Académicos"),
    dcc.Graph(figure=grafico_estado),

    html.H2("Mapa de Calor de Correlaciones"),
    dcc.Graph(figure=heatmap_corr),

    html.H2("Relación Asistencia vs Nota Final"),
    dcc.Graph(figure=grafico_dispersion_asistencia),

    html.H2("Relación Asistencia vs Nota Final por Modalidad"),
    dcc.Graph(figure=grafico_facet),

    html.H2("Prueba"),
    dcc.Graph(id='mi gráfico ejemplo', figure={
        'data': [{
            'x': df['x'],
            'y': df['y'],
            'type': 'bar'
            }]
    }),

    html.H1("Análisis de Estudiantes", style={"textAlign": "center"}),

    html.H2("📊 Tablas"),
    html.H4("Tabla 1: Asistencia promedio por aprobación"),
    dash_table.DataTable(data=tabla1.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla1.columns]),
    
    html.H4("Tabla 2: Tasa de deserción por modalidad"),
    dash_table.DataTable(data=tabla2.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla2.columns]),
    
    html.H4("Tabla 3: Asistencia promedio según aprobación y deserción"),
    dash_table.DataTable(data=tabla3.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla3.columns]),

    html.H2("📈 Gráficos"),
    dcc.Graph(figure=fig1),
    dcc.Graph(figure=fig2),
    dcc.Graph(figure=fig3)
    
])

# 7. Ejecutar app
if __name__ == "__main__":
    app.run(debug=True)