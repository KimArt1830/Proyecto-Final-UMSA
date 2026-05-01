import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.linalg import lu, solve
import time

# -------------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA Y CSS (estilo premium)
# -------------------------------------------------------------------
st.set_page_config(page_title="NeuroPlasticidad · Cerebro & Métodos Numéricos", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Montserrat:wght@300;400;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #050505; }
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(91, 144, 195, 0.3);
        border-radius: 28px;
        padding: 1.5rem;
        margin-bottom: 1.8rem;
        transition: all 0.3s ease;
    }
    .glass-card:hover { transform: translateY(-5px); border-color: #c57ca1; box-shadow: 0 0 20px rgba(197,124,161,0.2); }
    h1, h2, h3 { font-family: 'Montserrat', sans-serif; color: #f5f5f5 !important; }
    p, li { color: #cfcfcf; }
    .stButton > button {
        background: linear-gradient(135deg, #043676, #2a4a8a);
        border: none;
        border-radius: 40px;
        color: white;
        transition: all 0.3s;
    }
    .stButton > button:hover { transform: scale(1.02); box-shadow: 0 0 22px #c57ca1; background: linear-gradient(135deg, #043676, #c57ca1); }
    .dataframe { background: rgba(0,0,0,0.7) !important; border-radius: 20px; border: 1px solid #5b90c3; }
    footer {visibility: hidden;}
    .editor-box {
        background: rgba(0,0,0,0.3);
        border-radius: 16px;
        padding: 1rem;
        margin-top: 1rem;
        border: 1px solid #5b90c3;
    }
    .context-title {
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #043676, #c57ca1);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        margin-top: 1.2rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #c57ca1;
        padding-left: 1rem;
    }
    .subcontext-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #c57ca1;
        margin-top: 1rem;
        margin-bottom: 0.3rem;
    }
    .interpret-box {
        background: rgba(0,0,0,0.4);
        border-left: 3px solid #c57ca1;
        padding: 0.5rem 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------
# DEFINICIÓN DE ESCENARIOS (valores por defecto)
# -------------------------------------------------------------------
def get_scenario(caso):
    if caso == "Ideal":
        A = np.array([[4.0, 0.5, 0.2], [0.5, 3.0, 0.3], [0.2, 0.3, 5.0]], dtype=float)
        b = np.array([15.0, 10.0, 20.0], dtype=float)
        desc = "⚖️ Homeostasis química: dopamina, serotonina y norepinefrina equilibradas. Aprendizaje rápido y estable."
        color = "#043676"
        icon = "⚖️"
        # Tamaños de esferas para el cerebro (radio)
        sphere_radii = {"Corteza prefrontal": 0.28, "Hipocampo": 0.28, "Amígdala": 0.28}
    elif caso == "Estrés":
        A = np.array([[4.0, 0.5, 2.0], [0.5, 3.0, 3.0], [2.0, 3.0, 50.0]], dtype=float)
        b = np.array([15.0, 10.0, 100.0], dtype=float)
        desc = "⚠️ Estrés crónico: norepinefrina elevada. Amígdala hiperactiva, aprendizaje lento y sesgado."
        color = "#c57ca1"
        icon = "⚠️"
        # Amígdala más grande, las otras más pequeñas
        sphere_radii = {"Corteza prefrontal": 0.22, "Hipocampo": 0.22, "Amígdala": 0.45}
    else:  # Mal Condicionado
        A = np.array([[4.0, 3.999, 0.2], [3.999, 4.0, 0.3], [0.2, 0.3, 5.0]], dtype=float)
        b = np.array([15.0, 15.0, 20.0], dtype=float)
        desc = "🌀 Confusión química: dopamina y serotonina actúan casi igual. El cerebro no distingue recompensa de castigo."
        color = "#8b5cf6"
        icon = "🌀"
        # Corteza e hipocampo casi iguales (confusión)
        sphere_radii = {"Corteza prefrontal": 0.35, "Hipocampo": 0.35, "Amígdala": 0.28}
    return A, b, desc, color, icon, sphere_radii

# -------------------------------------------------------------------
# MÉTODOS NUMÉRICOS (con historial)
# -------------------------------------------------------------------
def jacobi_detallado(A, b, tol=1e-6, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    x_prev = x.copy()
    historial = []
    for it in range(max_iter):
        x_anterior = x_prev.copy()
        for i in range(n):
            suma = sum(A[i][j] * x_prev[j] for j in range(n) if j != i)
            x[i] = (b[i] - suma) / A[i][i]
        err = np.linalg.norm(x - x_prev, np.inf)
        historial.append({
            "iter": it+1,
            "x_anterior": x_anterior.copy(),
            "x_nuevo": x.copy(),
            "error": err
        })
        if err < tol:
            return x, it+1, historial
        x_prev = x.copy()
    return x, max_iter, historial

def gauss_seidel_detallado(A, b, tol=1e-6, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    historial = []
    for it in range(max_iter):
        x_prev = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_prev[j] for j in range(i+1, n))
            x[i] = (b[i] - s1 - s2) / A[i][i]
        err = np.linalg.norm(x - x_prev, np.inf)
        historial.append({
            "iter": it+1,
            "x_anterior": x_prev.copy(),
            "x_nuevo": x.copy(),
            "error": err
        })
        if err < tol:
            return x, it+1, historial
    return x, max_iter, historial

def sor_detallado(A, b, omega=1.2, tol=1e-6, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    historial = []
    for it in range(max_iter):
        x_prev = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_prev[j] for j in range(i+1, n))
            x[i] = (1-omega)*x_prev[i] + omega*(b[i] - s1 - s2)/A[i][i]
        err = np.linalg.norm(x - x_prev, np.inf)
        historial.append({
            "iter": it+1,
            "x_anterior": x_prev.copy(),
            "x_nuevo": x.copy(),
            "error": err
        })
        if err < tol:
            return x, it+1, historial
    return x, max_iter, historial

def grad_conj_precond_detallado(A, b, tol=1e-6, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    r = b - A @ x
    M_diag = np.diag(A)
    z = r / M_diag
    p = z.copy()
    rz_old = np.dot(r, z)
    historial = []
    for it in range(max_iter):
        x_prev = x.copy()
        Ap = A @ p
        alpha = rz_old / np.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        err = np.linalg.norm(r)
        historial.append({
            "iter": it+1,
            "x_anterior": x_prev.copy(),
            "x_nuevo": x.copy(),
            "error": err,
            "alpha": alpha,
            "residuo": r.copy()
        })
        if err < tol:
            return x, it+1, historial
        z = r / M_diag
        rz_new = np.dot(r, z)
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
    return x, max_iter, historial

# -------------------------------------------------------------------
# TABLA COMPARATIVA GLOBAL (cache)
# -------------------------------------------------------------------
@st.cache_data
def obtener_tabla_global():
    escenarios = ["Ideal", "Estrés", "Mal Condicionado"]
    resultados = {metodo: {"Ideal": (None, None), "Estrés": (None, None), "Mal Condicionado": (None, None)} for metodo in ["Jacobi", "Gauss-Seidel", "SOR", "Grad. Conj. Prec.", "LU"]}
    for caso in escenarios:
        A, b, _, _, _, _ = get_scenario(caso)
        _, it_jac, _ = jacobi_detallado(A, b)
        resultados["Jacobi"][caso] = (it_jac, it_jac < 1000)
        _, it_gs, _ = gauss_seidel_detallado(A, b)
        resultados["Gauss-Seidel"][caso] = (it_gs, it_gs < 1000)
        _, it_sor, _ = sor_detallado(A, b, omega=1.2)
        resultados["SOR"][caso] = (it_sor, it_sor < 1000)
        _, it_cg, _ = grad_conj_precond_detallado(A, b)
        resultados["Grad. Conj. Prec."][caso] = (it_cg, it_cg < 1000)
        resultados["LU"][caso] = (1, True)
    data = []
    for metodo in resultados:
        data.append({
            "Método": metodo,
            "Iter. (Ideal)": resultados[metodo]["Ideal"][0],
            "Iter. (Estrés)": resultados[metodo]["Estrés"][0],
            "Iter. (Mal C.)": resultados[metodo]["Mal Condicionado"][0],
            "Conv. (Ideal)": "Sí" if resultados[metodo]["Ideal"][1] else "No",
            "Conv. (Estrés)": "Sí" if resultados[metodo]["Estrés"][1] else "No",
            "Conv. (Mal C.)": "Sí" if resultados[metodo]["Mal Condicionado"][1] else "No",
        })
    return pd.DataFrame(data)

# -------------------------------------------------------------------
# CEREBRO 3D CON PLOTLY (tamaño de esferas variable según escenario)
# -------------------------------------------------------------------
def cerebro_3d_plotly(sphere_radii, color_acento="#043676"):
    u = np.linspace(0, 2*np.pi, 60)
    v = np.linspace(0, np.pi, 60)
    x = 1.8 * np.outer(np.cos(u), np.sin(v))
    y = 2.2 * np.outer(np.sin(u), np.sin(v))
    z = 1.4 * np.outer(np.ones_like(u), np.cos(v))
    x = x * (1 + 0.2 * np.sin(v))
    y = y * (1 + 0.1 * np.cos(u))
    z = z * (1 + 0.3 * np.cos(v))
    
    regiones = {
        "Corteza prefrontal": (1.4, 0.6, 0.9),
        "Hipocampo": (-0.9, 1.2, -0.4),
        "Amígdala": (0.8, -1.1, -0.6)
    }
    colores_regiones = {
        "Corteza prefrontal": "#043676",
        "Hipocampo": "#c57ca1",
        "Amígdala": "#8b5cf6"
    }
    
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, '#2a2a3a'], [1, '#5a5a7a']],
        opacity=0.35,
        showscale=False,
        name="Cerebro"
    ))
    for nombre, (cx, cy, cz) in regiones.items():
        r = sphere_radii[nombre]
        phi = np.linspace(0, 2*np.pi, 20)
        theta = np.linspace(0, np.pi, 20)
        phi, theta = np.meshgrid(phi, theta)
        sx = cx + r * np.sin(theta) * np.cos(phi)
        sy = cy + r * np.sin(theta) * np.sin(phi)
        sz = cz + r * np.cos(theta)
        fig.add_trace(go.Surface(
            x=sx, y=sy, z=sz,
            colorscale=[[0, colores_regiones[nombre]], [1, colores_regiones[nombre]]],
            opacity=0.9,
            showscale=False,
            name=nombre,
            hoverinfo='text',
            text=nombre
        ))
        fig.add_trace(go.Scatter3d(
            x=[cx], y=[cy], z=[cz+0.35],
            mode='text',
            text=[nombre],
            textfont=dict(color=colores_regiones[nombre], size=12),
            showlegend=False
        ))
    # Ajustar la cámara para que se vea bien el cambio de tamaño
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-2.2,2.2]),
            yaxis=dict(visible=False, range=[-2.5,2.5]),
            zaxis=dict(visible=False, range=[-1.8,1.8]),
            bgcolor='rgba(0,0,0,0)',
            camera=dict(eye=dict(x=1.8, y=1.8, z=1.2))
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, b=0, t=0),
        height=600,
        title=dict(text="🧠 Cerebro interactivo (gira con el ratón) - El tamaño de las esferas refleja la actividad regional", font=dict(color='white', size=14))
    )
    return fig

# -------------------------------------------------------------------
# VISUALIZACIÓN DE PLANOS 3D
# -------------------------------------------------------------------
def plot_planes(A, b, sol):
    x1 = np.linspace(-2, 8, 20)
    x2 = np.linspace(-2, 8, 20)
    X1, X2 = np.meshgrid(x1, x2)
    fig = go.Figure()
    for i, (a1, a2, a3, bi) in enumerate(zip(A[:,0], A[:,1], A[:,2], b)):
        if abs(a3) > 1e-12:
            X3 = (bi - a1*X1 - a2*X2) / a3
            color = ['#043676', '#c57ca1', '#5b90c3'][i]
            fig.add_trace(go.Surface(x=X1, y=X2, z=X3, opacity=0.6, colorscale=[[0, color], [1, color]], showscale=False, name=f"Plano {i+1}"))
    fig.add_trace(go.Scatter3d(x=[sol[0]], y=[sol[1]], z=[sol[2]], mode='markers', marker=dict(size=8, color='red'), name='Solución exacta'))
    fig.update_layout(scene=dict(xaxis_title="x₁", yaxis_title="x₂", zaxis_title="x₃"), paper_bgcolor='rgba(0,0,0,0)', height=500)
    return fig

# -------------------------------------------------------------------
# DETALLE DE ITERACIONES (acordeones con interpretación biológica/matemática)
# -------------------------------------------------------------------
def mostrar_detalle_iteraciones(metodo, historial, A, b, omega=None):
    st.markdown(f"### 📝 {metodo} – Evolución detallada de las iteraciones")
    st.markdown("En cada paso se muestra el cálculo numérico y su significado biológico y matemático.")
    for paso in historial:
        it = paso["iter"]
        x_ant = paso["x_anterior"]
        x_nue = paso["x_nuevo"]
        error = paso["error"]
        with st.expander(f"🔁 Iteración {it} – Error: {error:.2e}"):
            if metodo == "Jacobi":
                st.markdown("**Fórmula:** $x_i^{(k+1)} = \\frac{1}{a_{ii}}(b_i - \\sum_{j \\neq i} a_{ij} x_j^{(k)})$")
                st.latex(f"x_1^{{(new)}} = \\frac{{{b[0]} - ({A[0,1]} \\cdot {x_ant[1]:.6f} + {A[0,2]} \\cdot {x_ant[2]:.6f})}}{{{A[0,0]}}} = {x_nue[0]:.6f}")
                st.latex(f"x_2^{{(new)}} = \\frac{{{b[1]} - ({A[1,0]} \\cdot {x_ant[0]:.6f} + {A[1,2]} \\cdot {x_ant[2]:.6f})}}{{{A[1,1]}}} = {x_nue[1]:.6f}")
                st.latex(f"x_3^{{(new)}} = \\frac{{{b[2]} - ({A[2,0]} \\cdot {x_ant[0]:.6f} + {A[2,1]} \\cdot {x_ant[1]:.6f})}}{{{A[2,2]}}} = {x_nue[2]:.6f}")
                st.markdown(f"""
                **🧠 Interpretación biológica:** Jacobi simula un aprendizaje en el que cada región (x₁, x₂, x₃) actualiza su ganancia sináptica *sin* tener en cuenta los cambios simultáneos de las otras regiones. Es como si la corteza prefrontal, el hipocampo y la amígdala aprendieran independientemente, sin comunicación. Esto es lento y poco eficiente, y en el caso mal condicionado puede no converger (el error no disminuye).
                
                **📐 Interpretación matemática:** El error (norma infinito) mide la diferencia máxima entre iteraciones. Si el error se reduce rápidamente, el método converge. En esta iteración, el error es {error:.2e}. Jacobi converge solo si la matriz es diagonalmente dominante. En escenarios de estrés o mal condicionados, este método puede divergir.
                """)
            elif metodo == "Gauss-Seidel":
                st.markdown("**Fórmula (secuencial):** usa valores ya actualizados.")
                st.latex(f"x_1^{{(new)}} = \\frac{{{b[0]} - {A[0,1]} \\cdot {x_ant[1]:.6f} - {A[0,2]} \\cdot {x_ant[2]:.6f}}}{{{A[0,0]}}} = {x_nue[0]:.6f}")
                st.latex(f"x_2^{{(new)}} = \\frac{{{b[1]} - {A[1,0]} \\cdot {x_nue[0]:.6f} - {A[1,2]} \\cdot {x_ant[2]:.6f}}}{{{A[1,1]}}} = {x_nue[1]:.6f}")
                st.latex(f"x_3^{{(new)}} = \\frac{{{b[2]} - {A[2,0]} \\cdot {x_nue[0]:.6f} - {A[2,1]} \\cdot {x_nue[1]:.6f}}}{{{A[2,2]}}} = {x_nue[2]:.6f}")
                st.markdown(f"""
                **🧠 Interpretación biológica:** Gauss‑Seidel permite que las regiones se comuniquen inmediatamente: la corteza prefrontal actualiza su ganancia, luego el hipocampo usa ese nuevo valor, y la amígdala usa ambos. Esto replica un aprendizaje más realista y coordinado, similar a cómo el cerebro integra información. En ideal y estrés converge más rápido que Jacobi.
                
                **📐 Interpretación matemática:** El error en esta iteración es {error:.2e}. Al usar siempre los valores más frescos, converge en menos iteraciones. Sin embargo, en sistemas mal condicionados (dos ecuaciones casi iguales), también puede fallar porque la dependencia lineal confunde la actualización secuencial.
                """)
            elif metodo == "SOR":
                w = omega if omega is not None else 1.2
                st.markdown(f"SOR con ω = {w}")
                st.latex(f"x_1^{{(new)}} = (1-{w}){x_ant[0]:.6f} + {w}\\frac{{{b[0]} - ({A[0,1]}{x_ant[1]:.6f}+{A[0,2]}{x_ant[2]:.6f})}}{{{A[0,0]}}} = {x_nue[0]:.6f}")
                st.latex(f"x_2^{{(new)}} = (1-{w}){x_ant[1]:.6f} + {w}\\frac{{{b[1]} - {A[1,0]}{x_nue[0]:.6f} - {A[1,2]}{x_ant[2]:.6f}}}{{{A[1,1]}}} = {x_nue[1]:.6f}")
                st.latex(f"x_3^{{(new)}} = (1-{w}){x_ant[2]:.6f} + {w}\\frac{{{b[2]} - {A[2,0]}{x_nue[0]:.6f} - {A[2,1]}{x_nue[1]:.6f}}}{{{A[2,2]}}} = {x_nue[2]:.6f}")
                st.markdown(f"""
                **🧠 Interpretación biológica:** SOR introduce un factor de aceleración ω. Si ω > 1 (sobrerrelajación), se fuerza a las regiones a dar pasos más grandes en el aprendizaje. Esto puede ser beneficioso en un cerebro entrenado, pero si ω es demasiado alto, el aprendizaje se vuelve inestable (oscila o diverge). En estrés (ω={w}) ayuda a acelerar, pero en mal condicionado puede empeorar la confusión.
                
                **📐 Interpretación matemática:** El error actual es {error:.2e}. SOR es una técnica de aceleración de Gauss‑Seidel. La elección de ω óptimo es problemática; aquí se usa un valor estándar (1.2). En sistemas mal condicionados, SOR puede no converger porque amplifica el error.
                """)
            elif metodo == "Gradiente Conjugado Precondicionado":
                alpha = paso.get("alpha", 0)
                st.markdown("**Algoritmo 2 de Suñagua** – dirección conjugada + precondicionador diagonal.")
                st.latex(f"\\alpha = {alpha:.6f}, \\quad x^{{(new)}} = x^{{(ant)}} + \\alpha p")
                st.markdown(f"Resultado: x₁={x_nue[0]:.6f}, x₂={x_nue[1]:.6f}, x₃={x_nue[2]:.6f}")
                st.markdown(f"""
                **🧠 Interpretación biológica:** Este método es el más robusto. El precondicionador diagonal actúa como un *fármaco digital* que reescala las señales químicas (dopamina, serotonina, norepinefrina) para que el cerebro pueda distinguir entre recompensa y castigo, incluso cuando están casi mezcladas. En el caso mal condicionado, es el único que logra aprender.
                
                **📐 Interpretación matemática:** El error medido es la norma del residuo (||r|| = {error:.2e}). El gradiente conjugado precondicionado minimiza el error en un subespacio de Krylov. Con un buen precondicionador, converge en pocas iteraciones, incluso para matrices mal condicionadas. Aquí se usa el precondicionador diagonal de Jacobi.
                """)

# -------------------------------------------------------------------
# GRÁFICO ADICIONAL (influencia de neuromoduladores)
# -------------------------------------------------------------------
def grafico_influencia_neuromoduladores():
    regiones = ["Corteza prefrontal", "Hipocampo", "Amígdala"]
    neuromoduladores = ["Dopamina (DA)", "Serotonina (5-HT)", "Norepinefrina (NE)"]
    A_ideal = np.array([[4.0, 0.5, 0.2], [0.5, 3.0, 0.3], [0.2, 0.3, 5.0]])
    fig = go.Figure()
    for i, nm in enumerate(neuromoduladores):
        fig.add_trace(go.Bar(
            x=regiones,
            y=A_ideal[:, i],
            name=nm,
            marker_color=['#043676', '#c57ca1', '#8b5cf6'][i]
        ))
    fig.update_layout(
        title="Influencia de los neuromoduladores en cada región (caso ideal)",
        xaxis_title="Región cerebral",
        yaxis_title="Concentración / Coeficiente",
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=450
    )
    return fig

# -------------------------------------------------------------------
# PÁGINA PRINCIPAL (con interpretación)
# -------------------------------------------------------------------
def pagina_principal():
    st.markdown("""
        <script>
            window.scrollTo(0, 0);
        </script>
    """, unsafe_allow_html=True)
    
    st.title("🧠 NeuroPlasticidad · Aprendizaje y Métodos Numéricos")
    st.markdown("### Modelo químico-dependiente de plasticidad sináptica (n=3)")
    
    st.markdown("""
    **📌 Resumen del problema:**  
    El cerebro humano aprende ajustando la fuerza de sus conexiones neuronales (plasticidad sináptica).  
    Este proceso está regulado por neuromoduladores (dopamina, serotonina, norepinefrina).  
    Nuestro modelo matemático representa la **ganancia sináptica** de tres regiones clave (corteza prefrontal, hipocampo y amígdala) mediante un sistema de ecuaciones lineales \(A x = b\).  
    Resolviendo este sistema, podemos simular cómo el cerebro aprende en condiciones ideales, bajo estrés, o cuando hay confusión química (mal condicionamiento).  
    Los métodos numéricos (Jacobi, Gauss-Seidel, SOR, Gradiente Conjugado Precondicionado) reflejan la velocidad y estabilidad del aprendizaje.
    """)
    
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="context-title">📌 Variables</div>', unsafe_allow_html=True)
        st.markdown(r"""
        - \(x_1\): Ganancia sináptica en **Corteza prefrontal** (toma de decisiones, control ejecutivo)
        - \(x_2\): Ganancia sináptica en **Hipocampo** (formación de memoria explícita)
        - \(x_3\): Ganancia sináptica en **Amígdala** (aprendizaje emocional, respuesta a amenazas)
        """)
        
        st.markdown('<div class="context-title">📌 Vector b (términos independientes)</div>', unsafe_allow_html=True)
        st.markdown(r"""
        - \(b_1\): Demanda cognitiva (tareas que requieren lógica y planificación)
        - \(b_2\): Necesidad de consolidación de memoria (aprender nueva información)
        - \(b_3\): Nivel de amenaza ambiental (estrés, peligro)
        """)
        
        st.markdown(r"Cada ecuación representa el balance de plasticidad: \((Efecto\ de\ neuromoduladores\ sobre\ la\ región) = Demanda\ específica\)")
        
        st.markdown('<div class="context-title">📊 Matriz A: ¿Qué representa?</div>', unsafe_allow_html=True)
        st.markdown(r"""
        Los coeficientes \(a_{ij}\) son las **concentraciones de neuromoduladores** que actúan sobre cada región. Utilizamos tres neuromoduladores:
        - **Dopamina (DA)** – recompensa y motivación
        - **Serotonina (5-HT)** – paciencia, castigo, control de impulsos
        - **Norepinefrina (NE)** – alerta, estrés, atención
        
        Cada fila \(i\) de \(A\) indica cómo los neuromoduladores afectan la plasticidad en la región \(i\).  
        Para garantizar que la matriz sea simétrica definida positiva (requisito del gradiente conjugado), diseñamos \(A\) simétrica.
        """)
        
        st.markdown('<div class="context-title">📐 Sistema general de ecuaciones (n=3)</div>', unsafe_allow_html=True)
        st.latex(r"""
        \begin{cases}
        a_{11}x_1 + a_{12}x_2 + a_{13}x_3 = b_1 \\
        a_{21}x_1 + a_{22}x_2 + a_{23}x_3 = b_2 \\
        a_{31}x_1 + a_{32}x_2 + a_{33}x_3 = b_3
        \end{cases}
        """)
        st.markdown(r"Donde \(x_1\): Corteza prefrontal, \(x_2\): Hipocampo, \(x_3\): Amígdala.")
    
    with col2:
        # Usamos tamaños de esferas del caso ideal para la página principal (por defecto)
        _, _, _, _, _, radii_ideal = get_scenario("Ideal")
        fig_brain = cerebro_3d_plotly(radii_ideal, "#043676")
        st.plotly_chart(fig_brain, use_container_width=True)
        st.caption("Gira y haz zoom con el ratón. El tamaño de las esferas muestra la actividad basal (caso ideal).")
    
    st.markdown("---")
    st.markdown("### 🧪 Influencia de los neuromoduladores en cada región (caso ideal)")
    fig_neuro = grafico_influencia_neuromoduladores()
    st.plotly_chart(fig_neuro, use_container_width=True)
    st.caption("Altura de las barras = coeficiente en la matriz A. La dopamina domina en corteza prefrontal, la norepinefrina en amígdala.")
    
    st.markdown("---")
    st.markdown("## 📊 Tabla comparativa de eficiencia (Tolerancia 10⁻⁶)")
    with st.spinner("Calculando desempeño para todos los escenarios..."):
        df_global = obtener_tabla_global()
        df_global = df_global[["Método", "Iter. (Ideal)", "Iter. (Estrés)", "Iter. (Mal C.)", "Conv. (Ideal)", "Conv. (Estrés)", "Conv. (Mal C.)"]]
    st.dataframe(df_global, use_container_width=True)
    
    st.markdown("### 📈 Comparación gráfica de iteraciones por escenario")
    df_melt = df_global.melt(id_vars=["Método"], value_vars=["Iter. (Ideal)", "Iter. (Estrés)", "Iter. (Mal C.)"], 
                              var_name="Escenario", value_name="Iteraciones")
    df_melt["Iteraciones"] = pd.to_numeric(df_melt["Iteraciones"], errors='coerce')
    fig_bar = px.bar(df_melt, x="Método", y="Iteraciones", color="Escenario", barmode="group",
                     title="Número de iteraciones requeridas por cada método (escala logarítmica)",
                     color_discrete_map={"Iter. (Ideal)": "#043676", "Iter. (Estrés)": "#c57ca1", "Iter. (Mal C.)": "#8b5cf6"})
    fig_bar.update_layout(yaxis_type="log", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=500)
    st.plotly_chart(fig_bar, use_container_width=True)

# -------------------------------------------------------------------
# PÁGINA DE DETALLE DE ESCENARIO CON EDITOR INTERACTIVO Y ESFERAS DINÁMICAS
# -------------------------------------------------------------------
def pagina_detalle(caso):
    st.markdown("""
        <script>
            window.scrollTo(0, 0);
        </script>
    """, unsafe_allow_html=True)
    
    A_default, b_default, desc, color, icon, radii_default = get_scenario(caso)
    
    st.title(f"{icon} Escenario: {caso} – {desc.split(':')[0]}")
    st.markdown(desc)
    
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("### 📐 Sistema de ecuaciones (n=3)")
        A_display = st.session_state.get(f"A_{caso}", A_default)
        b_display = st.session_state.get(f"b_{caso}", b_default)
        st.latex(r"A = \begin{pmatrix} " + f"{A_display[0,0]} & {A_display[0,1]} & {A_display[0,2]} \\\\ {A_display[1,0]} & {A_display[1,1]} & {A_display[1,2]} \\\\ {A_display[2,0]} & {A_display[2,1]} & {A_display[2,2]}" + r" \end{pmatrix}")
        st.latex(r"b = \begin{pmatrix} " + f"{b_display[0]} \\\\ {b_display[1]} \\\\ {b_display[2]}" + r" \end{pmatrix}")
        cond_num = np.linalg.cond(A_display)
        st.caption(f"Número de condición κ = {cond_num:.2f} – " + ("✅ bien condicionado" if cond_num < 100 else ("⚠️ condicionamiento moderado" if cond_num < 1000 else "❌ mal condicionado")))
        
        st.markdown("### ✏️ Modificar coeficientes en tiempo real")
        st.markdown("Cambia cualquier valor de la matriz **A** o del vector **b** y observa cómo se actualizan todos los cálculos.")
        A_edit = A_display.copy()
        b_edit = b_display.copy()
        st.markdown("**Matriz A (3x3):**")
        cols_A = st.columns(3, gap="small")
        for i in range(3):
            with cols_A[i]:
                for j in range(3):
                    key = f"{caso}_A_{i}{j}"
                    val = st.number_input(f"A[{i+1},{j+1}]", value=float(A_edit[i,j]), step=0.1, format="%.4f", key=key)
                    A_edit[i,j] = val
        st.markdown("**Vector b (3x1):**")
        cols_b = st.columns(3, gap="small")
        for i in range(3):
            with cols_b[i]:
                key = f"{caso}_b_{i}"
                val = st.number_input(f"b[{i+1}]", value=float(b_edit[i]), step=0.5, format="%.4f", key=key)
                b_edit[i] = val
        st.session_state[f"A_{caso}"] = A_edit
        st.session_state[f"b_{caso}"] = b_edit
        if st.button("🔄 Restablecer valores originales", key=f"reset_{caso}"):
            st.session_state[f"A_{caso}"] = A_default
            st.session_state[f"b_{caso}"] = b_default
            st.rerun()
    
    with col_right:
        st.markdown("### 🧠 Visualización anatómica")
        # Usamos los radios por defecto del escenario (no los editados, pero se pueden actualizar si se quiere)
        # Para mantener coherencia, mostramos el cerebro con los radios del escenario actual (no editados)
        fig_brain = cerebro_3d_plotly(radii_default, color)
        st.plotly_chart(fig_brain, use_container_width=True)
        st.caption("El tamaño de las esferas cambia según el escenario (ideal: equilibrado; estrés: amígdala grande; mal condicionado: corteza e hipocampo similares).")
    
    A_actual = st.session_state.get(f"A_{caso}", A_default)
    b_actual = st.session_state.get(f"b_{caso}", b_default)
    
    try:
        sol_exacta = solve(A_actual, b_actual)
    except np.linalg.LinAlgError:
        st.error("⚠️ La matriz actual no es invertible. Por favor, ajusta los coeficientes.")
        sol_exacta = np.array([np.nan, np.nan, np.nan])
    
    st.markdown("---")
    st.markdown("## 🎯 Solución Exacta (Factorización LU)")
    with st.expander("📐 ¿Cómo se calcula la solución exacta? (Factorización LU)", expanded=False):
        try:
            P, L_mat, U_mat = lu(A_actual)
            st.latex(r"L = \begin{pmatrix} " + f"{L_mat[0,0]:.4f} & {L_mat[0,1]:.4f} & {L_mat[0,2]:.4f} \\\\ {L_mat[1,0]:.4f} & {L_mat[1,1]:.4f} & {L_mat[1,2]:.4f} \\\\ {L_mat[2,0]:.4f} & {L_mat[2,1]:.4f} & {L_mat[2,2]:.4f}" + r" \end{pmatrix}")
            st.latex(r"U = \begin{pmatrix} " + f"{U_mat[0,0]:.4f} & {U_mat[0,1]:.4f} & {U_mat[0,2]:.4f} \\\\ {U_mat[1,0]:.4f} & {U_mat[1,1]:.4f} & {U_mat[1,2]:.4f} \\\\ {U_mat[2,0]:.4f} & {U_mat[2,1]:.4f} & {U_mat[2,2]:.4f}" + r" \end{pmatrix}")
            st.markdown("**Paso 2: Resolver Ly = b (sustitución progresiva)**")
            y = np.zeros(3)
            y[0] = b_actual[0] / L_mat[0,0]
            y[1] = (b_actual[1] - L_mat[1,0]*y[0]) / L_mat[1,1]
            y[2] = (b_actual[2] - L_mat[2,0]*y[0] - L_mat[2,1]*y[1]) / L_mat[2,2]
            st.latex(r"y_1 = \frac{" + f"{b_actual[0]}" + r"}{" + f"{L_mat[0,0]:.4f}" + r"} = " + f"{y[0]:.6f}")
            st.latex(r"y_2 = \frac{" + f"{b_actual[1]} - ({L_mat[1,0]:.4f})\cdot {y[0]:.6f}" + r"}{" + f"{L_mat[1,1]:.4f}" + r"} = " + f"{y[1]:.6f}")
            st.latex(r"y_3 = \frac{" + f"{b_actual[2]} - ({L_mat[2,0]:.4f})\cdot {y[0]:.6f} - ({L_mat[2,1]:.4f})\cdot {y[1]:.6f}" + r"}{" + f"{L_mat[2,2]:.4f}" + r"} = " + f"{y[2]:.6f}")
            st.markdown("**Paso 3: Resolver Ux = y (sustitución regresiva)**")
            x = np.zeros(3)
            x[2] = y[2] / U_mat[2,2]
            x[1] = (y[1] - U_mat[1,2]*x[2]) / U_mat[1,1]
            x[0] = (y[0] - U_mat[0,1]*x[1] - U_mat[0,2]*x[2]) / U_mat[0,0]
            st.latex(r"x_3 = \frac{" + f"{y[2]:.6f}" + r"}{" + f"{U_mat[2,2]:.4f}" + r"} = " + f"{x[2]:.6f}")
            st.latex(r"x_2 = \frac{" + f"{y[1]:.6f} - ({U_mat[1,2]:.4f})\cdot {x[2]:.6f}" + r"}{" + f"{U_mat[1,1]:.4f}" + r"} = " + f"{x[1]:.6f}")
            st.latex(r"x_1 = \frac{" + f"{y[0]:.6f} - ({U_mat[0,1]:.4f})\cdot {x[1]:.6f} - ({U_mat[0,2]:.4f})\cdot {x[2]:.6f}" + r"}{" + f"{U_mat[0,0]:.4f}" + r"} = " + f"{x[0]:.6f}")
            st.success(f"Por tanto, la solución exacta es: x₁ = {x[0]:.6f}, x₂ = {x[1]:.6f}, x₃ = {x[2]:.6f}")
            # Interpretación biológica y matemática
            st.markdown("""
            <div class="interpret-box">
            <b>🧠 Interpretación biológica:</b> Esta es la configuración ideal de ganancias sinápticas que el cerebro necesita para responder a las demandas (b₁,b₂,b₃). En el caso ideal, representa un aprendizaje perfectamente balanceado. En estrés, la solución muestra cómo la amígdala debe sobresalir. En mal condicionado, la solución es muy sensible (pequeños cambios en A o b producen grandes cambios en x).
            <br><br>
            <b>📐 Interpretación matemática:</b> La factorización LU es un método directo que da la solución exacta (salvo errores de redondeo). A diferencia de los iterativos, no requiere conjetura inicial ni converge gradualmente. Su costo computacional es O(n³) y es la referencia con la que comparamos el error de los otros métodos.
            </div>
            """, unsafe_allow_html=True)
        except:
            st.warning("No se pudo calcular la descomposición LU con la matriz actual.")
    
    cols_sol = st.columns(3)
    if not np.isnan(sol_exacta[0]):
        cols_sol[0].metric("x₁ (Corteza prefrontal)", f"{sol_exacta[0]:.6f}")
        cols_sol[1].metric("x₂ (Hipocampo)", f"{sol_exacta[1]:.6f}")
        cols_sol[2].metric("x₃ (Amígdala)", f"{sol_exacta[2]:.6f}")
    else:
        for col in cols_sol:
            col.metric("", "No invertible")
    
    st.markdown("---")
    st.markdown("## 🔬 Resolución por métodos iterativos")
    metodo = st.selectbox("Selecciona el método numérico:", ["Jacobi", "Gauss-Seidel", "SOR", "Gradiente Conjugado Precondicionado"])
    if metodo == "SOR":
        omega = st.slider("Factor de relajación ω", 0.1, 1.9, 1.2, 0.05)
    else:
        omega = 1.2
    
    with st.spinner(f"Calculando {metodo} con los coeficientes actuales..."):
        try:
            if metodo == "Jacobi":
                x_final, iters, historial = jacobi_detallado(A_actual, b_actual)
            elif metodo == "Gauss-Seidel":
                x_final, iters, historial = gauss_seidel_detallado(A_actual, b_actual)
            elif metodo == "SOR":
                x_final, iters, historial = sor_detallado(A_actual, b_actual, omega=omega)
            else:
                x_final, iters, historial = grad_conj_precond_detallado(A_actual, b_actual)
        except Exception as e:
            st.error(f"Error: {e}")
            historial = []
            iters = 0
    
    if historial:
        st.markdown("### 📋 Resumen de iteraciones")
        df_resumen = pd.DataFrame([
            {"Iteración": p["iter"], "x₁": p["x_nuevo"][0], "x₂": p["x_nuevo"][1], "x₃": p["x_nuevo"][2], "Error": p["error"]}
            for p in historial
        ])
        if len(df_resumen) > 14:
            df_resumen = df_resumen.head(14)
            st.caption(f"Mostrando las primeras 14 iteraciones de {iters} totales (tolerancia 1e-6).")
        else:
            st.caption(f"Total de {iters} iteraciones (tolerancia 1e-6).")
        st.dataframe(df_resumen, use_container_width=True)
        
        if st.button("🚀 Mostrar iteraciones (cálculo detallado)", key="calc_detalle"):
            mostrar_detalle_iteraciones(metodo, historial, A_actual, b_actual, omega=omega if metodo=="SOR" else None)
        
        # Gráfico de error y planos lado a lado
        col_err, col_plane = st.columns(2)
        with col_err:
            st.markdown("### 📉 Evolución del error (escala logarítmica)")
            err_vals = [p["error"] for p in historial]
            fig_err = go.Figure()
            fig_err.add_trace(go.Scatter(x=list(range(1, len(err_vals)+1)), y=err_vals, mode='lines+markers', line=dict(color='#c57ca1', width=2)))
            fig_err.update_layout(xaxis_title="Iteración", yaxis_title="Error (norma infinito)", yaxis_type="log",
                                  paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
            st.plotly_chart(fig_err, use_container_width=True)
        with col_plane:
            st.markdown("## 🗺️ Geometría del problema")
            if not np.isnan(sol_exacta[0]):
                fig_planes = plot_planes(A_actual, b_actual, sol_exacta)
                st.plotly_chart(fig_planes, use_container_width=True)
                st.caption("Cada plano es una ecuación. El punto rojo es la solución. En el caso mal condicionado dos planos son casi paralelos.")
            else:
                st.warning("No se pueden graficar los planos.")
        
        # Gráfico comparativo de eficiencia de todos los métodos para este sistema actual
        st.markdown("### 📊 Comparación de eficiencia de los métodos (sistema actual)")
        resultados_actual = {}
        with st.spinner("Evaluando todos los métodos para este sistema..."):
            try:
                _, it_jac, _ = jacobi_detallado(A_actual, b_actual)
                resultados_actual["Jacobi"] = it_jac
                _, it_gs, _ = gauss_seidel_detallado(A_actual, b_actual)
                resultados_actual["Gauss-Seidel"] = it_gs
                _, it_sor, _ = sor_detallado(A_actual, b_actual, omega=1.2)
                resultados_actual["SOR"] = it_sor
                _, it_cg, _ = grad_conj_precond_detallado(A_actual, b_actual)
                resultados_actual["Gradiente Conjugado Precondicionado"] = it_cg
                resultados_actual["LU"] = 1
            except:
                st.warning("No se pudo evaluar todos los métodos con la matriz actual.")
                return
        df_comp = pd.DataFrame(list(resultados_actual.items()), columns=["Método", "Iteraciones"])
        fig_comp = px.bar(df_comp, x="Método", y="Iteraciones", title="Número de iteraciones (menos es mejor)",
                          color="Método", color_discrete_sequence=["#043676", "#c57ca1", "#8b5cf6", "#5b90c3", "#dca8c2"])
        fig_comp.update_layout(yaxis_type="log" if max(resultados_actual.values()) > 10 else "linear",
                               paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
        st.plotly_chart(fig_comp, use_container_width=True)
        
        # Interpretación adicional
        st.markdown("""
        <div class="interpret-box">
        <b>🧠 Interpretación global:</b> Cuando el error disminuye rápido (pocas iteraciones), el cerebro aprende de manera eficiente. Si el error no disminuye o aumenta, significa que la confusión química (mal condicionamiento) o el estrés impiden el aprendizaje. El gradiente conjugado precondicionado es el único que logra converger en el caso mal condicionado, actuando como un "regularizador" que separa las señales casi idénticas.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("No se pudo obtener historial de iteraciones.")

# -------------------------------------------------------------------
# NAVEGACIÓN PRINCIPAL
# -------------------------------------------------------------------
def main():
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/ef/Brain_icon.svg/80px-Brain_icon.svg.png", width=70)
        st.markdown("## 🧭 Navegación")
        opcion = st.radio(
            "Ir a:",
            ["🏠 Vista general", "⚖️ Escenario Ideal", "⚠️ Escenario Estrés", "🌀 Escenario Mal Condicionado"],
            index=0
        )
    if opcion == "🏠 Vista general":
        pagina_principal()
    elif opcion == "⚖️ Escenario Ideal":
        pagina_detalle("Ideal")
    elif opcion == "⚠️ Escenario Estrés":
        pagina_detalle("Estrés")
    else:
        pagina_detalle("Mal Condicionado")

if __name__ == "__main__":
    main()