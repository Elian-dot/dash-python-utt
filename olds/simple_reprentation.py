import sqlite3
import pandas as pd
import dash
from dash import dcc, html, dash_table
import plotly.express as px
import plotly.figure_factory as ff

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
tabla1 = df.groupby("estado")["asistencia"].mean().reset_index()

# Tabla 2: tasa de deserción por modalidad
tabla2 = df.groupby("modalidad")["deserto"].mean().reset_index()

# Tabla 3: asistencia promedio según estado y deserción
tabla3 = df.groupby(["estado", "deserto"])["asistencia"].mean().reset_index()

# -----------------------------
# 4. Gráficos
# -----------------------------

# Gráfico 1: Boxplot asistencia vs estado
fig1 = px.box(df, x="estado", y="asistencia", points="all",
              title="Asistencia vs Estado",
              labels={"estado": "Estado del Estudiante", "asistencia": "% Asistencia"})

# Gráfico 2: Barra deserción por modalidad
fig2 = px.bar(tabla2, x="modalidad", y="deserto",
              title="Tasa de Deserción por Modalidad",
              labels={"deserto": "Proporción de Deserción"})

# Gráfico 3: Heatmap asistencia promedio según estado y deserción
pivot = tabla3.pivot(index="estado", columns="deserto", values="asistencia")
z = pivot.values
x = ["No Desertó (0)", "Desertó (1)"]
y = list(pivot.index)  # ["Aprobado", "No Apto"]
fig3 = ff.create_annotated_heatmap(z, x=x, y=y, colorscale="Blues")
fig3.update_layout(title="Asistencia promedio según Estado y Deserción")

# -----------------------------
# 5. App Dash
# -----------------------------
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Análisis de Estudiantes", style={"textAlign": "center"}),

    html.H2("Tablas"),
    html.H4("Tabla Asistencia promedio por estado"),
    dash_table.DataTable(data=tabla1.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla1.columns]),
    
    html.H4("Tabla Tasa de deserción por modalidad"),
    dash_table.DataTable(data=tabla2.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla2.columns]),
    
    html.H4("Tabla Asistencia promedio según estado y deserción"),
    dash_table.DataTable(data=tabla3.to_dict("records"), columns=[{"name": i, "id": i} for i in tabla3.columns]),

    html.H2("📈 Gráficos"),
    dcc.Graph(figure=fig1),
    dcc.Graph(figure=fig2),
    dcc.Graph(figure=fig3)
])

if __name__ == "__main__":
    app.run(debug=True)
