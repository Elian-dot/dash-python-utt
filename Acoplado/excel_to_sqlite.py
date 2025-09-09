import pandas as pd
import sqlite3

# 1. Leer el archivo Excel
df = pd.read_excel("informe.xlsx")

# 2. Conectar a la base de datos SQLite (se crea si no existe)
conexion = sqlite3.connect("estudiantes.db")

# 3. Exportar los datos a la tabla 'estudiantes'
df.to_sql("estudiantes", conexion, if_exists="replace", index=False)

# 4. Cerrar conexión
conexion.close()

print("✅ Datos importados de Excel a SQLite3")
