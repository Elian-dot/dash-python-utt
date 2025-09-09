# =============================================================================
# SISTEMA DE ANÁLISIS EDUCATIVO - DASHBOARD EMPRESARIAL
# Desarrollado por: Experto en Ingeniería de Análisis de Datos
# Librerías: pandas, dash, plotly
# =============================================================================

import pandas as pd
import numpy as np
import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# 1. CLASE PRINCIPAL PARA MANEJO DE DATOS
# =============================================================================

class DataProcessor:
    """
    Clase para procesar y limpiar los datos educativos.
    Maneja la carga, limpieza y preparación de datos para análisis.
    """
    
    def __init__(self, csv_path=None):
        """
        Inicializa el procesador de datos.
        
        Args:
            csv_path (str): Ruta al archivo CSV. Si es None, genera datos de ejemplo.
        """
        self.df = None
        if csv_path:
            self.load_data(csv_path)
        else:
            self.generate_sample_data()
        
        self.clean_data()
    
    def generate_sample_data(self, n_students=500):
        """
        Genera datos de ejemplo para demostración del sistema.
        
        Args:
            n_students (int): Número de estudiantes a generar
        """
        np.random.seed(42)  # Para reproducibilidad
        
        # Listas de valores posibles
        modalidades = ['Presencial', 'Virtual', 'Mixta']
        sedes = ['Sede Norte', 'Sede Sur', 'Sede Centro', 'Sede Oriente']
        programas = [
            'Desarrollo de Software', 'Administración de Redes',
            'Soporte Técnico', 'Diseño Gráfico', 'Marketing Digital',
            'Contabilidad', 'Recursos Humanos'
        ]
        estados = ['Aprobado', 'No Apto', 'En Proceso']
        
        # Generación de datos sintéticos realistas
        data = []
        
        for i in range(n_students):
            # Datos básicos del estudiante
            student_id = f"EST{str(i+1).zfill(4)}"
            doc_id = np.random.randint(10000000, 99999999)
            name = f"Estudiante {i+1}"
            email = f"estudiante{i+1}@institucion.edu.co"
            
            # Variables académicas correlacionadas
            modalidad = np.random.choice(modalidades)
            sede = np.random.choice(sedes)
            programa = np.random.choice(programas)
            
            # Horas totales según programa (algunos requieren más horas)
            horas_base = {'Desarrollo de Software': 120, 'Administración de Redes': 100,
                         'Soporte Técnico': 80, 'Diseño Gráfico': 90, 'Marketing Digital': 85,
                         'Contabilidad': 95, 'Recursos Humanos': 75}
            horas_totales = horas_base[programa] + np.random.randint(-20, 30)
            
            # % Asistencia (influye en el rendimiento)
            asistencia = np.random.normal(85, 12)
            asistencia = max(30, min(100, asistencia))  # Entre 30% y 100%
            
            # Notas correlacionadas con asistencia
            factor_asistencia = asistencia / 100
            nota1 = np.random.normal(3.5 + factor_asistencia, 0.8)
            nota2 = np.random.normal(3.5 + factor_asistencia, 0.8)
            
            # Nota final como promedio con pequeña variación
            nota_final = (nota1 + nota2) / 2 + np.random.normal(0, 0.2)
            
            # Limitar notas entre 0 y 5
            nota1 = max(0, min(5, nota1))
            nota2 = max(0, min(5, nota2))
            nota_final = max(0, min(5, nota_final))
            
            # Estado según nota final
            if nota_final >= 3.0:
                estado = 'Aprobado'
            elif nota_final >= 2.0:
                estado = 'En Proceso' if np.random.random() > 0.3 else 'No Apto'
            else:
                estado = 'No Apto'
            
            data.append({
                'ID': student_id,
                'Número de Identificación': doc_id,
                'Nombre Completo': name,
                'Correo Institucional': email,
                'Modalidad': modalidad,
                'Sede': sede,
                'Horas Totales': int(horas_totales),
                '% Asistencia': round(asistencia, 1),
                'Programa Técnico': programa,
                'Nota 1': round(nota1, 1),
                'Nota 2': round(nota2, 1),
                'Nota Final': round(nota_final, 1),
                'Estado': estado
            })
        
        self.df = pd.DataFrame(data)
        print(f"✅ Datos de ejemplo generados: {len(self.df)} estudiantes")
    
    def load_data(self, csv_path):
        """
        Carga datos desde archivo CSV.
        
        Args:
            csv_path (str): Ruta al archivo CSV
        """
        try:
            self.df = pd.read_csv(csv_path, encoding='utf-8')
            print(f"✅ Datos cargados exitosamente: {len(self.df)} registros")
        except FileNotFoundError:
            print(f"❌ Archivo no encontrado: {csv_path}")
            print("Generando datos de ejemplo...")
            self.generate_sample_data()
        except Exception as e:
            print(f"❌ Error al cargar datos: {e}")
            print("Generando datos de ejemplo...")
            self.generate_sample_data()
    
    def clean_data(self):
        """
        Limpia y prepara los datos para análisis.
        """
        if self.df is None:
            return
        
        # Convertir columnas numéricas
        numeric_columns = ['Horas Totales', '% Asistencia', 'Nota 1', 'Nota 2', 'Nota Final']
        
        for col in numeric_columns:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        # Manejar valores nulos
        # Para columnas numéricas, usar la mediana
        for col in numeric_columns:
            if col in self.df.columns:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Para columnas categóricas, usar moda o valor por defecto
        categorical_columns = ['Modalidad', 'Sede', 'Programa Técnico', 'Estado']
        for col in categorical_columns:
            if col in self.df.columns:
                self.df[col].fillna(self.df[col].mode().iloc[0] if not self.df[col].mode().empty else 'No Especificado', inplace=True)
        
        # Validar rangos de datos
        if '% Asistencia' in self.df.columns:
            self.df['% Asistencia'] = self.df['% Asistencia'].clip(0, 100)
        
        for nota_col in ['Nota 1', 'Nota 2', 'Nota Final']:
            if nota_col in self.df.columns:
                self.df[nota_col] = self.df[nota_col].clip(0, 5)
        
        print("✅ Datos limpiados y preparados para análisis")

# =============================================================================
# 2. CLASE PARA GENERACIÓN DE GRÁFICOS
# =============================================================================

class ChartGenerator:
    """
    Clase para generar todas las visualizaciones del dashboard.
    Utiliza plotly para crear gráficos interactivos y profesionales.
    """
    
    def __init__(self, dataframe):
        """
        Inicializa el generador de gráficos.
        
        Args:
            dataframe (pd.DataFrame): DataFrame con los datos educativos
        """
        self.df = dataframe
        self.color_palette = px.colors.qualitative.Set3
    
    def create_attendance_histogram(self, filtered_df=None):
        """
        Crea histograma de distribución de asistencia.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        fig = px.histogram(
            df, 
            x='% Asistencia',
            nbins=20,
            title='📊 Distribución de % de Asistencia',
            labels={'% Asistencia': 'Porcentaje de Asistencia', 'count': 'Número de Estudiantes'},
            color_discrete_sequence=['#3498db']
        )
        
        fig.add_vline(x=df['% Asistencia'].mean(), line_dash="dash", 
                     annotation_text=f"Promedio: {df['% Asistencia'].mean():.1f}%")
        
        fig.update_layout(
            xaxis_title="Porcentaje de Asistencia (%)",
            yaxis_title="Número de Estudiantes",
            showlegend=False
        )
        
        return fig
    
    def create_attendance_vs_grade_scatter(self, filtered_df=None):
        """
        Crea scatter plot de Asistencia vs Nota Final.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        fig = px.scatter(
            df,
            x='% Asistencia',
            y='Nota Final',
            color='Estado',
            size='Horas Totales',
            hover_data=['Programa Técnico', 'Modalidad'],
            title='📈 Relación: % Asistencia vs Nota Final',
            labels={'% Asistencia': 'Porcentaje de Asistencia (%)', 'Nota Final': 'Nota Final (0-5)'}
        )
        
        # Línea de tendencia
        import plotly.graph_objects as go
        from sklearn.linear_model import LinearRegression
        
        # Calcular correlación
        correlation = df['% Asistencia'].corr(df['Nota Final'])
        
        fig.add_annotation(
            text=f"Correlación: {correlation:.3f}",
            xref="paper", yref="paper",
            x=0.02, y=0.98, showarrow=False,
            font=dict(size=12, color="black"),
            bgcolor="rgba(255,255,255,0.8)"
        )
        
        return fig
    
    def create_modality_performance_bar(self, filtered_df=None):
        """
        Crea gráfico de barras agrupadas: Modalidad vs Notas promedio.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        # Calcular promedios por modalidad
        modality_stats = df.groupby('Modalidad').agg({
            'Nota 1': 'mean',
            'Nota 2': 'mean',
            'Nota Final': 'mean'
        }).round(2)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Nota 1',
            x=modality_stats.index,
            y=modality_stats['Nota 1'],
            marker_color='#e74c3c'
        ))
        
        fig.add_trace(go.Bar(
            name='Nota 2',
            x=modality_stats.index,
            y=modality_stats['Nota 2'],
            marker_color='#f39c12'
        ))
        
        fig.add_trace(go.Bar(
            name='Nota Final',
            x=modality_stats.index,
            y=modality_stats['Nota Final'],
            marker_color='#27ae60'
        ))
        
        fig.update_layout(
            title='📊 Rendimiento Promedio por Modalidad',
            xaxis_title='Modalidad de Estudio',
            yaxis_title='Nota Promedio (0-5)',
            barmode='group'
        )
        
        return fig
    
    def create_campus_boxplot(self, filtered_df=None):
        """
        Crea boxplot de Sede vs Nota Final.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        fig = px.box(
            df,
            x='Sede',
            y='Nota Final',
            title='📦 Distribución de Notas Finales por Sede',
            labels={'Sede': 'Sede Académica', 'Nota Final': 'Nota Final (0-5)'}
        )
        
        fig.update_layout(
            xaxis_title="Sede Académica",
            yaxis_title="Nota Final (0-5)"
        )
        
        return fig
    
    def create_status_pie_chart(self, filtered_df=None):
        """
        Crea gráfico de torta del Estado de estudiantes.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        status_counts = df['Estado'].value_counts()
        
        fig = px.pie(
            values=status_counts.values,
            names=status_counts.index,
            title='🥧 Distribución de Estados Académicos',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        # Agregar porcentajes
        fig.update_traces(
            textposition='inside',
            textinfo='percent+label'
        )
        
        return fig
    
    def create_hours_vs_grade_scatter(self, filtered_df=None):
        """
        Crea scatter plot de Horas Totales vs Nota Final.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        fig = px.scatter(
            df,
            x='Horas Totales',
            y='Nota Final',
            color='Programa Técnico',
            title='⏱️ Relación: Horas Totales vs Nota Final',
            labels={'Horas Totales': 'Horas Totales del Programa', 'Nota Final': 'Nota Final (0-5)'}
        )
        
        return fig
    
    def create_program_ranking(self, filtered_df=None):
        """
        Crea ranking horizontal de programas técnicos por nota final.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        program_avg = df.groupby('Programa Técnico')['Nota Final'].mean().sort_values(ascending=True)
        
        fig = px.bar(
            x=program_avg.values,
            y=program_avg.index,
            orientation='h',
            title='🏆 Ranking de Programas Técnicos por Nota Final Promedio',
            labels={'x': 'Nota Final Promedio (0-5)', 'y': 'Programa Técnico'},
            color=program_avg.values,
            color_continuous_scale='RdYlGn'
        )
        
        fig.update_layout(
            xaxis_title="Nota Final Promedio (0-5)",
            yaxis_title="Programa Técnico"
        )
        
        return fig
    
    def create_program_attendance_bar(self, filtered_df=None):
        """
        Crea gráfico de barras de asistencia promedio por programa.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        program_attendance = df.groupby('Programa Técnico')['% Asistencia'].mean().sort_values(ascending=False)
        
        fig = px.bar(
            x=program_attendance.index,
            y=program_attendance.values,
            title='📅 Asistencia Promedio por Programa Técnico',
            labels={'x': 'Programa Técnico', 'y': 'Asistencia Promedio (%)'},
            color=program_attendance.values,
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            xaxis_title="Programa Técnico",
            yaxis_title="Asistencia Promedio (%)",
            xaxis_tickangle=-45
        )
        
        return fig
    
    def create_correlation_heatmap(self, filtered_df=None):
        """
        Crea mapa de calor de correlaciones.
        """
        df = filtered_df if filtered_df is not None else self.df
        
        # Seleccionar solo columnas numéricas para correlación
        numeric_cols = ['Horas Totales', '% Asistencia', 'Nota 1', 'Nota 2', 'Nota Final']
        correlation_matrix = df[numeric_cols].corr()
        
        fig = px.imshow(
            correlation_matrix,
            title='🔥 Mapa de Calor - Correlaciones entre Variables',
            labels=dict(color="Correlación"),
            color_continuous_scale='RdBu',
            aspect="auto"
        )
        
        # Agregar valores de correlación en el mapa
        fig.update_traces(
            text=correlation_matrix.round(3).values,
            texttemplate="%{text}",
            textfont={"size": 10}
        )
        
        return fig

# =============================================================================
# 3. APLICACIÓN DASH PRINCIPAL
# =============================================================================

class EducationalDashboard:
    """
    Clase principal que maneja la aplicación Dash.
    Crea la interfaz de usuario y maneja la interactividad.
    """
    
    def __init__(self, data_processor):
        """
        Inicializa el dashboard.
        
        Args:
            data_processor (DataProcessor): Instancia del procesador de datos
        """
        self.data_processor = data_processor
        self.chart_generator = ChartGenerator(data_processor.df)
        self.app = dash.Dash(__name__)
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """
        Configura el diseño del dashboard.
        """
        # Obtener opciones para los dropdowns
        modalidades = ['Todas'] + sorted(self.data_processor.df['Modalidad'].unique().tolist())
        sedes = ['Todas'] + sorted(self.data_processor.df['Sede'].unique().tolist())
        programas = ['Todos'] + sorted(self.data_processor.df['Programa Técnico'].unique().tolist())
        
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🎓 Sistema de Análisis Educativo Empresarial", 
                       style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '10px'}),
                html.H3("Dashboard Interactivo de Rendimiento Académico", 
                       style={'textAlign': 'center', 'color': '#7f8c8d', 'marginBottom': '30px'}),
            ]),
            
            # Controles de filtrado
            html.Div([
                html.Div([
                    html.Label("🏢 Filtrar por Modalidad:", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='modalidad-dropdown',
                        options=[{'label': i, 'value': i} for i in modalidades],
                        value='Todas',
                        style={'marginBottom': '10px'}
                    )
                ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
                
                html.Div([
                    html.Label("🏛️ Filtrar por Sede:", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='sede-dropdown',
                        options=[{'label': i, 'value': i} for i in sedes],
                        value='Todas',
                        style={'marginBottom': '10px'}
                    )
                ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
                
                html.Div([
                    html.Label("📚 Filtrar por Programa:", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='programa-dropdown',
                        options=[{'label': i, 'value': i} for i in programas],
                        value='Todos',
                        style={'marginBottom': '10px'}
                    )
                ], style={'width': '30%', 'display': 'inline-block'})
            ], style={'marginBottom': '30px', 'padding': '20px', 'backgroundColor': '#ecf0f1', 'borderRadius': '10px'}),
            
            # Métricas principales
            html.Div(id='metrics-cards', style={'marginBottom': '30px'}),
            
            # Pestañas para organizar los gráficos
            dcc.Tabs(id="main-tabs", value='tab-overview', children=[
                # Pestaña 1: Vista General
                dcc.Tab(label='📊 Vista General', value='tab-overview', children=[
                    html.Div([
                        # Fila 1
                        html.Div([
                            html.Div([
                                dcc.Graph(id='attendance-histogram')
                            ], style={'width': '48%', 'display': 'inline-block'}),
                            
                            html.Div([
                                dcc.Graph(id='status-pie-chart')
                            ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '4%'})
                        ]),
                        
                        # Fila 2
                        html.Div([
                            dcc.Graph(id='modality-performance-bar')
                        ], style={'marginTop': '20px'})
                    ])
                ]),
                
                # Pestaña 2: Análisis de Rendimiento
                dcc.Tab(label='📈 Análisis de Rendimiento', value='tab-performance', children=[
                    html.Div([
                        # Fila 1
                        html.Div([
                            html.Div([
                                dcc.Graph(id='attendance-vs-grade-scatter')
                            ], style={'width': '48%', 'display': 'inline-block'}),
                            
                            html.Div([
                                dcc.Graph(id='hours-vs-grade-scatter')
                            ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '4%'})
                        ]),
                        
                        # Fila 2
                        html.Div([
                            dcc.Graph(id='campus-boxplot')
                        ], style={'marginTop': '20px'})
                    ])
                ]),
                
                # Pestaña 3: Programas Técnicos
                dcc.Tab(label='🏆 Programas Técnicos', value='tab-programs', children=[
                    html.Div([
                        # Fila 1
                        html.Div([
                            dcc.Graph(id='program-ranking')
                        ]),
                        
                        # Fila 2
                        html.Div([
                            html.Div([
                                dcc.Graph(id='program-attendance-bar')
                            ], style={'width': '48%', 'display': 'inline-block'}),
                            
                            html.Div([
                                dcc.Graph(id='correlation-heatmap')
                            ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '4%'})
                        ])
                    ])
                ])
            ])
        ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
    
    def get_filtered_data(self, modalidad, sede, programa):
        """
        Filtra los datos según los valores seleccionados en los dropdowns.
        """
        df_filtered = self.data_processor.df.copy()
        
        if modalidad != 'Todas':
            df_filtered = df_filtered[df_filtered['Modalidad'] == modalidad]
        
        if sede != 'Todas':
            df_filtered = df_filtered[df_filtered['Sede'] == sede]
        
        if programa != 'Todos':
            df_filtered = df_filtered[df_filtered['Programa Técnico'] == programa]
        
        return df_filtered
    
    def setup_callbacks(self):
        """
        Configura todos los callbacks para la interactividad del dashboard.
        """
        # Callback para métricas principales
        @self.app.callback(
            Output('metrics-cards', 'children'),
            [Input('modalidad-dropdown', 'value'),
             Input('sede-dropdown', 'value'),
             Input('programa-dropdown', 'value')]
        )
        def update_metrics(modalidad, sede, programa):
            df_filtered = self.get_filtered_data(modalidad, sede, programa)
            
            total_students = len(df_filtered)
            avg_grade = df_filtered['Nota Final'].mean()
            avg_attendance = df_filtered['% Asistencia'].mean()
            approval_rate = (df_filtered['Estado'] == 'Aprobado').sum() / total_students * 100 if total_students > 0 else 0
            
            return html.Div([
                html.Div([
                    html.H3(f"{total_students}", style={'color': '#3498db', 'margin': '0'}),
                    html.P("Total Estudiantes", style={'margin': '0', 'fontSize': '14px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'backgroundColor': '#ffffff', 
                         'borderRadius': '10px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'width': '22%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.H3(f"{avg_grade:.2f}", style={'color': '#27ae60', 'margin': '0'}),
                    html.P("Nota Promedio", style={'margin': '0', 'fontSize': '14px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'backgroundColor': '#ffffff', 
                         'borderRadius': '10px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'width': '22%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.H3(f"{avg_attendance:.1f}%", style={'color': '#f39c12', 'margin': '0'}),
                    html.P("Asistencia Promedio", style={'margin': '0', 'fontSize': '14px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'backgroundColor': '#ffffff', 
                         'borderRadius': '10px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'width': '22%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.H3(f"{approval_rate:.1f}%", style={'color': '#e74c3c', 'margin': '0'}),
                    html.P("Tasa de Aprobación", style={'margin': '0', 'fontSize': '14px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'backgroundColor': '#ffffff', 
                         'borderRadius': '10px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'width': '22%', 'display': 'inline-block'})
            ])
        
        # Callbacks para todos los gráficos
        @self.app.callback(
            [Output('attendance-histogram', 'figure'),
             Output('attendance-vs-grade-scatter', 'figure'),
             Output('modality-performance-bar', 'figure'),
             Output('campus-boxplot', 'figure'),
             Output('status-pie-chart', 'figure'),
             Output('hours-vs-grade-scatter', 'figure'),
             Output('program-ranking', 'figure'),
             Output('program-attendance-bar', 'figure'),
             Output('correlation-heatmap', 'figure')],
            [Input('modalidad-dropdown', 'value'),
             Input('sede-dropdown', 'value'),
             Input('programa-dropdown', 'value')]
        )
        def update_all_graphs(modalidad, sede, programa):
            df_filtered = self.get_filtered_data(modalidad, sede, programa)
            
            # Generar todos los gráficos con datos filtrados
            chart_gen = ChartGenerator(df_filtered)
            
            return (
                chart_gen.create_attendance_histogram(),
                chart_gen.create_attendance_vs_grade_scatter(),
                chart_gen.create_modality_performance_bar(),
                chart_gen.create_campus_boxplot(),
                chart_gen.create_status_pie_chart(),
                chart_gen.create_hours_vs_grade_scatter(),
                chart_gen.create_program_ranking(),
                chart_gen.create_program_attendance_bar(),
                chart_gen.create_correlation_heatmap()
            )
    
    def run_server(self, debug=True, port=8050):
        """
        Ejecuta el servidor del dashboard.
        """
        print(f"🚀 Iniciando Dashboard en http://localhost:{port}")
        print("📊 Dashboard de Análisis Educativo listo para usar")
        self.app.run(debug=debug, port=port)

# =============================================================================
# 4. FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """
    Función principal para ejecutar el sistema de análisis educativo.
    """
    print("=" * 70)
    print("🎓 SISTEMA DE ANÁLISIS EDUCATIVO EMPRESARIAL")
    print("   Desarrollado con pandas, dash y plotly")
    print("=" * 70)
    
    # Paso 1: Inicializar procesador de datos
    print("\n📂 Paso 1: Cargando y procesando datos...")
    data_processor = DataProcessor()
    # Si tienes un archivo CSV, descomenta la siguiente línea:
    # data_processor = DataProcessor('ruta_a_tu_archivo.csv')
    
    # Paso 2: Mostrar resumen de datos
    print(f"\n📊 Resumen de datos cargados:")
    print(f"   • Total de estudiantes: {len(data_processor.df)}")
    print(f"   • Modalidades disponibles: {data_processor.df['Modalidad'].nunique()}")
    print(f"   • Sedes disponibles: {data_processor.df['Sede'].nunique()}")
    print(f"   • Programas técnicos: {data_processor.df['Programa Técnico'].nunique()}")
    print(f"   • Nota promedio general: {data_processor.df['Nota Final'].mean():.2f}")
    print(f"   • Asistencia promedio: {data_processor.df['% Asistencia'].mean():.1f}%")
    
    # Paso 3: Crear y ejecutar dashboard
    print(f"\n🚀 Paso 2: Creando dashboard interactivo...")
    dashboard = EducationalDashboard(data_processor)
    
    # Paso 4: Instrucciones para el usuario
    print(f"\n✅ Dashboard configurado exitosamente!")
    print(f"\n📋 INSTRUCCIONES DE USO:")
    print(f"   1. El dashboard se abrirá en tu navegador web")
    print(f"   2. Utiliza los filtros superiores para explorar datos específicos")
    print(f"   3. Navega entre las pestañas para ver diferentes análisis:")
    print(f"      • Vista General: Métricas principales y distribuciones")
    print(f"      • Análisis de Rendimiento: Correlaciones y comparaciones")
    print(f"      • Programas Técnicos: Rankings y análisis por programa")
    print(f"   4. Los gráficos son interactivos: haz hover, zoom y selecciona datos")
    print(f"   5. Para detener el servidor, presiona Ctrl+C en la terminal")
    
    print(f"\n🎯 CARACTERÍSTICAS PRINCIPALES:")
    print(f"   ✓ 10 visualizaciones interactivas diferentes")
    print(f"   ✓ Filtros dinámicos por modalidad, sede y programa")
    print(f"   ✓ Métricas en tiempo real según filtros aplicados")
    print(f"   ✓ Interfaz profesional y fácil de usar")
    print(f"   ✓ Análisis de correlaciones y tendencias")
    print(f"   ✓ Compatible con archivos CSV propios")
    
    # Ejecutar el dashboard
    dashboard.run_server(debug=True, port=8050)

# =============================================================================
# 5. CLASE ADICIONAL PARA EXPORTACIÓN DE REPORTES (OPCIONAL)
# =============================================================================

class ReportExporter:
    """
    Clase opcional para exportar reportes y análisis estadísticos.
    Permite generar resúmenes ejecutivos de los datos.
    """
    
    def __init__(self, dataframe):
        """
        Inicializa el exportador de reportes.
        
        Args:
            dataframe (pd.DataFrame): DataFrame con los datos educativos
        """
        self.df = dataframe
    
    def generate_executive_summary(self):
        """
        Genera un resumen ejecutivo de los datos.
        
        Returns:
            dict: Diccionario con métricas clave
        """
        total_students = len(self.df)
        avg_final_grade = self.df['Nota Final'].mean()
        avg_attendance = self.df['% Asistencia'].mean()
        
        # Análisis por estado
        status_distribution = self.df['Estado'].value_counts(normalize=True) * 100
        
        # Análisis por modalidad
        modality_performance = self.df.groupby('Modalidad').agg({
            'Nota Final': 'mean',
            '% Asistencia': 'mean'
        }).round(2)
        
        # Top programas
        top_programs = self.df.groupby('Programa Técnico')['Nota Final'].mean().sort_values(ascending=False)
        
        # Correlaciones importantes
        attendance_grade_corr = self.df['% Asistencia'].corr(self.df['Nota Final'])
        hours_grade_corr = self.df['Horas Totales'].corr(self.df['Nota Final'])
        
        summary = {
            'metricas_generales': {
                'total_estudiantes': total_students,
                'nota_promedio': round(avg_final_grade, 2),
                'asistencia_promedio': round(avg_attendance, 1),
                'tasa_aprobacion': round(status_distribution.get('Aprobado', 0), 1)
            },
            'distribucion_estados': status_distribution.round(1).to_dict(),
            'rendimiento_por_modalidad': modality_performance.to_dict(),
            'top_3_programas': top_programs.head(3).round(2).to_dict(),
            'correlaciones_clave': {
                'asistencia_vs_nota': round(attendance_grade_corr, 3),
                'horas_vs_nota': round(hours_grade_corr, 3)
            }
        }
        
        return summary
    
    def print_executive_summary(self):
        """
        Imprime un resumen ejecutivo formateado en consola.
        """
        summary = self.generate_executive_summary()
        
        print("\n" + "="*60)
        print("📈 RESUMEN EJECUTIVO - ANÁLISIS EDUCATIVO")
        print("="*60)
        
        print(f"\n🎯 MÉTRICAS GENERALES:")
        metrics = summary['metricas_generales']
        print(f"   • Total de estudiantes: {metrics['total_estudiantes']:,}")
        print(f"   • Nota promedio general: {metrics['nota_promedio']}/5.0")
        print(f"   • Asistencia promedio: {metrics['asistencia_promedio']}%")
        print(f"   • Tasa de aprobación: {metrics['tasa_aprobacion']}%")
        
        print(f"\n📊 DISTRIBUCIÓN DE ESTADOS:")
        for estado, porcentaje in summary['distribucion_estados'].items():
            print(f"   • {estado}: {porcentaje}%")
        
        print(f"\n🏢 RENDIMIENTO POR MODALIDAD:")
        for modalidad, datos in summary['rendimiento_por_modalidad'].items():
            print(f"   • {modalidad}:")
            print(f"     - Nota promedio: {datos['Nota Final']}")
            print(f"     - Asistencia promedio: {datos['% Asistencia']}%")
        
        print(f"\n🏆 TOP 3 PROGRAMAS (por nota promedio):")
        for i, (programa, nota) in enumerate(summary['top_3_programas'].items(), 1):
            print(f"   {i}. {programa}: {nota}/5.0")
        
        print(f"\n🔗 CORRELACIONES IMPORTANTES:")
        correlaciones = summary['correlaciones_clave']
        print(f"   • Asistencia vs Nota Final: {correlaciones['asistencia_vs_nota']}")
        print(f"   • Horas Totales vs Nota Final: {correlaciones['horas_vs_nota']}")
        
        print(f"\n💡 INSIGHTS CLAVE:")
        if correlaciones['asistencia_vs_nota'] > 0.3:
            print(f"   ✓ Existe correlación positiva entre asistencia y rendimiento")
        if metrics['tasa_aprobacion'] < 70:
            print(f"   ⚠️  La tasa de aprobación está por debajo del 70%")
        if metrics['asistencia_promedio'] < 80:
            print(f"   ⚠️  La asistencia promedio está por debajo del 80%")
        
        print("="*60)

# =============================================================================
# 6. UTILIDADES ADICIONALES
# =============================================================================

def create_sample_csv():
    """
    Crea un archivo CSV de ejemplo para testing.
    """
    print("📝 Creando archivo CSV de ejemplo...")
    
    # Crear instancia del procesador para generar datos
    processor = DataProcessor()
    
    # Guardar como CSV
    filename = 'datos_estudiantes_ejemplo.csv'
    processor.df.to_csv(filename, index=False, encoding='utf-8')
    
    print(f"✅ Archivo CSV creado: {filename}")
    print(f"   • Contiene {len(processor.df)} registros de estudiantes")
    print(f"   • Puedes usar este archivo para probar la carga desde CSV")
    
    return filename

def validate_csv_structure(csv_path):
    """
    Valida que un archivo CSV tenga la estructura correcta.
    
    Args:
        csv_path (str): Ruta al archivo CSV
    
    Returns:
        tuple: (es_valido, mensaje)
    """
    required_columns = [
        'ID', 'Número de Identificación', 'Nombre Completo', 'Correo Institucional',
        'Modalidad', 'Sede', 'Horas Totales', '% Asistencia', 'Programa Técnico',
        'Nota 1', 'Nota 2', 'Nota Final', 'Estado'
    ]
    
    try:
        df = pd.read_csv(csv_path, nrows=5)  # Solo leer primeras 5 filas para validar
        
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            return False, f"Columnas faltantes: {', '.join(missing_columns)}"
        
        return True, "Estructura del CSV es correcta"
        
    except Exception as e:
        return False, f"Error al leer CSV: {str(e)}"

# =============================================================================
# 7. EJECUCIÓN PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    try:
        # Opción para crear CSV de ejemplo
        import sys
        
        if len(sys.argv) > 1 and sys.argv[1] == '--create-sample':
            create_sample_csv()
            print("\n🔄 ¿Deseas ejecutar el dashboard ahora? (y/n): ", end="")
            response = input().lower().strip()
            if response != 'y':
                sys.exit(0)
        
        # Ejecutar aplicación principal
        main()
        
    except KeyboardInterrupt:
        print("\n\n👋 Dashboard detenido por el usuario. ¡Hasta luego!")
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)}")
        print("💡 Tip: Verifica que tengas instaladas las librerías necesarias:")
        print("   pip install pandas dash plotly")
        
    finally:
        print("\n📊 Gracias por usar el Sistema de Análisis Educativo")