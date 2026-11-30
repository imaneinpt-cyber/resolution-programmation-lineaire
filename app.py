import streamlit as st
import pulp
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

# --------------------------------------------------
# CONFIGURATION DE L'APPLICATION
# --------------------------------------------------

st.set_page_config(
    page_title="Résolution de programmation linéaire",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Résolution graphique d'un programme linéaire")
st.write(
    "Cette application permet de résoudre un programme linéaire "
    "à deux variables avec la méthode du simplexe et la méthode graphique."
)

st.divider()

# --------------------------------------------------
# 1. SAISIE DE LA FONCTION OBJECTIF
# --------------------------------------------------

st.header("1. Fonction objectif")

col1, col2, col3 = st.columns(3)

with col1:
    type_optimisation = st.selectbox(
        "Type d'optimisation",
        ["Maximisation", "Minimisation"]
    )

with col2:
    c1 = st.number_input(
        "Coefficient de x1",
        value=100.0,
        key="objectif_x1"
    )

with col3:
    c2 = st.number_input(
        "Coefficient de x2",
        value=200.0,
        key="objectif_x2"
    )

st.latex(
    f"Z = {c1}x_1 + {c2}x_2"
)

# --------------------------------------------------
# 2. SAISIE DES CONTRAINTES
# --------------------------------------------------

st.divider()
st.header("2. Contraintes")

nombre_contraintes = st.number_input(
    "Nombre de contraintes",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

contraintes = []

for i in range(int(nombre_contraintes)):
    st.subheader(f"Contrainte {i + 1}")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        a = st.number_input(
            f"Coefficient x1 (C{i+1})",
            value=[4.0, 2.0, 0.0][i] if i < 3 else 1.0,
            key=f"a_{i}"
        )

    with col2:
        b = st.number_input(
            f"Coefficient x2 (C{i+1})",
            value=[3.0, 1.0, 1.0][i] if i < 3 else 1.0,
            key=f"b_{i}"
        )

    with col3:
        signe = st.selectbox(
            f"Signe (C{i+1})",
            ["<=", ">=", "="],
            key=f"signe_{i}"
        )

    with col4:
        limite = st.number_input(
            f"Second membre (C{i+1})",
            value=[240.0, 100.0, 60.0][i] if i < 3 else 10.0,
            key=f"limite_{i}"
        )

    with col5:
        st.write("")
        st.write("")
        st.latex(
            f"{a}x_1 + {b}x_2 {signe} {limite}"
        )

    contraintes.append((a, b, signe, limite))

# --------------------------------------------------
# 3. FONCTIONS POUR LE CALCUL DES SOMMETS
# --------------------------------------------------

def est_realisable(x, y, contraintes, tolerance=1e-7):
    """Vérifie si un point respecte toutes les contraintes."""

    if x < -tolerance or y < -tolerance:
        return False

    for a, b, signe, limite in contraintes:
        valeur = a * x + b * y

        if signe == "<=" and valeur > limite + tolerance:
            return False

        if signe == ">=" and valeur < limite - tolerance:
            return False

        if signe == "=" and abs(valeur - limite) > tolerance:
            return False

    return True


def calculer_sommets(contraintes):
    """Calcule les intersections des droites frontières."""

    droites = [
        (1.0, 0.0, 0.0),  # x1 = 0
        (0.0, 1.0, 0.0)   # x2 = 0
    ]

    for a, b, signe, limite in contraintes:
        droites.append((a, b, limite))

    sommets = []

    for droite1, droite2 in combinations(droites, 2):
        a1, b1, c1 = droite1
        a2, b2, c2 = droite2

        determinant = a1 * b2 - a2 * b1

        if abs(determinant) < 1e-10:
            continue

        x = (c1 * b2 - c2 * b1) / determinant
        y = (a1 * c2 - a2 * c1) / determinant

        if est_realisable(x, y, contraintes):
            point = (round(max(0.0, x), 8), round(max(0.0, y), 8))

            if not any(
                abs(point[0] - p[0]) < 1e-7
                and abs(point[1] - p[1]) < 1e-7
                for p in sommets
            ):
                sommets.append(point)

    return sommets


# --------------------------------------------------
# 4. BOUTON DE RESOLUTION
# --------------------------------------------------

st.divider()

if st.button("🚀 Résoudre le programme", type="primary"):

    st.header("3. Résolution du programme")

    try:
        # Création du problème
        if type_optimisation == "Maximisation":
            prob = pulp.LpProblem(
                "Programme_lineaire",
                pulp.LpMaximize
            )
        else:
            prob = pulp.LpProblem(
                "Programme_lineaire",
                pulp.LpMinimize
            )

        # Création des variables de décision
        # Elles sont positives ou nulles.
        x1 = pulp.LpVariable(
            "x1", 0, None, pulp.LpContinuous
        )

        x2 = pulp.LpVariable(
            "x2", 0, None, pulp.LpContinuous
        )

        # Fonction objectif
        prob += c1 * x1 + c2 * x2, "Fonction_objectif"

        # Ajout des contraintes
        for i, (a, b, signe, limite) in enumerate(contraintes):
            expression = a * x1 + b * x2

            if signe == "<=":
                prob += expression <= limite, f"Contrainte_{i+1}"

            elif signe == ">=":
                prob += expression >= limite, f"Contrainte_{i+1}"

            else:
                prob += expression == limite, f"Contrainte_{i+1}"

        # ------------------------------------------
        # VERIFICATION DU SOLVEUR CBC
        # ------------------------------------------

        st.info("Vérification du solveur CBC...")

        solveur = pulp.PULP_CBC_CMD(msg=False)

        if not solveur.available():
            st.error("Le solveur CBC n'est pas disponible.")
            st.write(
                "Solveurs disponibles :",
                pulp.listSolvers(onlyAvailable=True)
            )
            st.stop()

        st.success("Le solveur CBC est disponible !")

        # ------------------------------------------
        # RESOLUTION
        # ------------------------------------------

        resultat = prob.solve(solveur)

        statut = pulp.LpStatus[prob.status]

        st.subheader("Résultat de la résolution")

        st.write(f"**Statut :** {statut}")

        if prob.status != pulp.LpStatusOptimal:
            st.error(
                "Aucune solution optimale finie n'a été trouvée."
            )
            st.stop()

        valeur_x1 = pulp.value(x1)
        valeur_x2 = pulp.value(x2)
        valeur_z = pulp.value(prob.objective)

        st.success("Programme résolu avec succès !")

        col1, col2, col3 = st.columns(3)

        col1.metric("Valeur optimale de x1", f"{valeur_x1:.4f}")
        col2.metric("Valeur optimale de x2", f"{valeur_x2:.4f}")
        col3.metric("Valeur optimale de Z", f"{valeur_z:.4f}")

        st.latex(
            f"Z_{{optimal}} = {c1}({valeur_x1:.4f}) "
            f"+ {c2}({valeur_x2:.4f}) = {valeur_z:.4f}"
        )

        # ------------------------------------------
        # 5. TABLEAU DES SOMMETS REALISABLES
        # ------------------------------------------

        st.divider()
        st.header("4. Sommets de la région réalisable")

        sommets = calculer_sommets(contraintes)

        if sommets:
            donnees = []

            for x, y in sommets:
                z = c1 * x + c2 * y

                donnees.append({
                    "x1": x,
                    "x2": y,
                    "Z": z
                })

            st.dataframe(
                donnees,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning(
                "Aucun sommet réalisable n'a été calculé."
            )

        # ------------------------------------------
        # 6. REPRESENTATION GRAPHIQUE
        # ------------------------------------------

        st.divider()
        st.header("5. Représentation graphique")

        # Détermination des limites du graphique
        valeurs_x = [valeur_x1]
        valeurs_y = [valeur_x2]

        for x, y in sommets:
            valeurs_x.append(x)
            valeurs_y.append(y)

        # Ajout des intersections avec les axes pour cadrer
        for a, b, signe, limite in contraintes:
            if abs(a) > 1e-10:
                x_intercept = limite / a
                if x_intercept >= 0:
                    valeurs_x.append(x_intercept)

            if abs(b) > 1e-10:
                y_intercept = limite / b
                if y_intercept >= 0:
                    valeurs_y.append(y_intercept)

        max_x = max(valeurs_x) if valeurs_x else 10
        max_y = max(valeurs_y) if valeurs_y else 10

        max_x = max(10, max_x * 1.25 + 1)
        max_y = max(10, max_y * 1.25 + 1)

        # Création du graphique
        fig, ax = plt.subplots(figsize=(10, 7))

        x_range = np.linspace(0, max_x, 500)

        # Tracé des contraintes
        for i, (a, b, signe, limite) in enumerate(contraintes):

            if abs(b) > 1e-10:
                y_range = (limite - a * x_range) / b

                ax.plot(
                    x_range,
                    y_range,
                    label=f"C{i+1}: {a}x1 + {b}x2 {signe} {limite}"
                )

            elif abs(a) > 1e-10:
                x_vertical = limite / a

                ax.axvline(
                    x=x_vertical,
                    label=f"C{i+1}: {a}x1 {signe} {limite}"
                )

            elif signe == "=" and abs(limite) < 1e-10:
                ax.axhline(0, label=f"C{i+1}")

        # Région réalisable à partir des sommets calculés
        if len(sommets) >= 3:
            centre_x = sum(p[0] for p in sommets) / len(sommets)
            centre_y = sum(p[1] for p in sommets) / len(sommets)

            sommets_tries = sorted(
                sommets,
                key=lambda p: np.arctan2(
                    p[1] - centre_y,
                    p[0] - centre_x
                )
            )

            polygon_x = [p[0] for p in sommets_tries]
            polygon_y = [p[1] for p in sommets_tries]

            ax.fill(
                polygon_x,
                polygon_y,
                alpha=0.2,
                label="Région réalisable"
            )

        elif len(sommets) == 2:
            ax.plot(
                [p[0] for p in sommets],
                [p[1] for p in sommets],
                linewidth=4,
                label="Région réalisable"
            )

        elif len(sommets) == 1:
            ax.scatter(
                sommets[0][0],
                sommets[0][1],
                label="Région réalisable"
            )

        # Point optimal
        ax.scatter(
            valeur_x1,
            valeur_x2,
            color="red",
            s=120,
            zorder=5,
            label="Solution optimale"
        )

        ax.annotate(
            f"Optimal ({valeur_x1:.2f}, {valeur_x2:.2f})",
            (valeur_x1, valeur_x2),
            xytext=(10, 10),
            textcoords="offset points"
        )

        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)

        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title("Représentation graphique du programme linéaire")

        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)

        ax.grid(True)
        ax.legend()
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.success("Résolution terminée !")

    except Exception as e:
        st.error(f"Une erreur est survenue : {e}")
        st.exception(e)

# --------------------------------------------------
# PIED DE PAGE
# --------------------------------------------------

st.divider()

st.caption(
    "Application de résolution de programmes linéaires "
    "à deux variables avec Python, Streamlit et PuLP."
)


  
     


          
       
        
      
       

      
       
       
