import streamlit as st
import pulp
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

# --------------------------------------------------
# CONFIGURATION DE L'APPLICATION
# --------------------------------------------------

st.set_page_config(
    page_title="Résolution graphique d'un PL",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Résolution graphique d'un programme linéaire")

st.markdown(
    "Application de résolution graphique des programmes "
    "linéaires à deux variables avec Python, Streamlit et PuLP."
)

st.info("Les variables x1 et x2 sont supposées positives ou nulles.")

# --------------------------------------------------
# 1. FONCTION OBJECTIF
# --------------------------------------------------

st.header("1. Fonction objectif")

sens = st.radio(
    "Type d'optimisation :",
    ["Maximisation", "Minimisation"],
    horizontal=True
)

col1, col2 = st.columns(2)

with col1:
    c1 = st.number_input(
        "Coefficient de x1",
        value=100.0,
        key="objectif_x1"
    )

with col2:
    c2 = st.number_input(
        "Coefficient de x2",
        value=200.0,
        key="objectif_x2"
    )

st.latex(f"Z = {c1}x_1 + {c2}x_2")

# --------------------------------------------------
# 2. CONTRAINTES
# --------------------------------------------------

st.header("2. Contraintes")

nombre = st.number_input(
    "Nombre de contraintes :",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

contraintes = []

for i in range(int(nombre)):

    st.subheader(f"Contrainte {i + 1}")

    col1, col2, col3, col4 = st.columns(4)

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
        d = st.number_input(
            f"Second membre (C{i+1})",
            value=[240.0, 100.0, 60.0][i] if i < 3 else 100.0,
            key=f"d_{i}"
        )

    contraintes.append((a, b, signe, d))

# --------------------------------------------------
# 3. RESOLUTION DU PROGRAMME LINEAIRE
# --------------------------------------------------

st.header("3. Résolution du programme linéaire")

if st.button("🚀 Résoudre le programme", type="primary"):

    try:

        # Création du problème
        if sens == "Maximisation":
            prob = pulp.LpProblem(
                "Programme_lineaire",
                pulp.LpMaximize
            )
        else:
            prob = pulp.LpProblem(
                "Programme_lineaire",
                pulp.LpMinimize
            )

        # Création des variables
        x1 = pulp.LpVariable(
            "x1",
            lowBound=0
        )

        x2 = pulp.LpVariable(
            "x2",
            lowBound=0
        )

        # Fonction objectif
        prob += c1 * x1 + c2 * x2, "Fonction_objectif"

        # Ajout des contraintes
        for i, (a, b, signe, d) in enumerate(contraintes):

            expression = a * x1 + b * x2

            if signe == "<=":
                prob += expression <= d, f"C{i+1}"

            elif signe == ">=":
                prob += expression >= d, f"C{i+1}"

            else:
                prob += expression == d, f"C{i+1}"

        # ------------------------------------------
        # VERIFICATION DU SOLVEUR CBC
        # ------------------------------------------

        st.write("Vérification du solveur CBC...")

        solveur = pulp.COIN_CMD(msg=False)

        if not solveur.available():

            st.error(
                "Le solveur CBC n'est pas disponible. "
                "Vérifie l'installation de pulp[cbc] "
                "dans requirements.txt."
            )

            st.write(
                "Solveurs disponibles :",
                pulp.listSolvers(onlyAvailable=True)
            )

            st.stop()

        st.success("Le solveur CBC est disponible.")

        # ------------------------------------------
        # RESOLUTION
        # ------------------------------------------

        resultat = prob.solve(solveur)

        # Statut de résolution
        statut = pulp.LpStatus[prob.status]

        if prob.status != pulp.LpStatusOptimal:

            st.error(
                f"Le programme n'a pas obtenu de solution optimale. "
                f"Statut : {statut}"
            )

            st.stop()

        # Récupération des valeurs
        valeur_x1 = pulp.value(x1)
        valeur_x2 = pulp.value(x2)
        valeur_z = pulp.value(prob.objective)

        if valeur_x1 is None or valeur_x2 is None:

            st.error("Les valeurs des variables sont indisponibles.")

            st.stop()

        # ------------------------------------------
        # 4. AFFICHAGE DE LA SOLUTION
        # ------------------------------------------

        st.success(f"Résolution terminée : {statut}")

        st.header("4. Solution optimale")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Valeur optimale de x1",
            f"{valeur_x1:.4f}"
        )

        col2.metric(
            "Valeur optimale de x2",
            f"{valeur_x2:.4f}"
        )

        col3.metric(
            "Valeur optimale de Z",
            f"{valeur_z:.4f}"
        )

        st.latex(
            f"x_1^* = {valeur_x1:.4f}, "
            f"\\quad x_2^* = {valeur_x2:.4f}"
        )

        # ------------------------------------------
        # 5. CALCUL DES SOMMETS
        # ------------------------------------------

        st.header("5. Tableau des sommets")

        droites = [
            (a, b, d)
            for a, b, signe, d in contraintes
        ]

        # Droites des axes et des contraintes
        points = [(0.0, 0.0)]

        for a, b, d in droites:

            if abs(a) > 1e-10:
                points.append((d / a, 0.0))

            if abs(b) > 1e-10:
                points.append((0.0, d / b))

        # Intersections entre les contraintes
        for (a1, b1, d1), (a2, b2, d2) in combinations(
            droites, 2
        ):

            determinant = a1 * b2 - a2 * b1

            if abs(determinant) > 1e-10:

                px = (d1 * b2 - d2 * b1) / determinant

                py = (a1 * d2 - a2 * d1) / determinant

                points.append((px, py))

        # Vérification des points admissibles
        sommets = []

        for px, py in points:

            if px < -1e-7 or py < -1e-7:
                continue

            valide = True

            for a, b, signe, d in contraintes:

                valeur = a * px + b * py

                if signe == "<=" and valeur > d + 1e-7:
                    valide = False

                elif signe == ">=" and valeur < d - 1e-7:
                    valide = False

                elif signe == "=" and abs(valeur - d) > 1e-7:
                    valide = False

            if valide:

                deja_present = any(
                    abs(px - sx) < 1e-6
                    and abs(py - sy) < 1e-6
                    for sx, sy in sommets
                )

                if not deja_present:
                    sommets.append((px, py))

        # Tableau des sommets
        if sommets:

            centre_x = np.mean([p[0] for p in sommets])
            centre_y = np.mean([p[1] for p in sommets])

            sommets.sort(
                key=lambda p: np.arctan2(
                    p[1] - centre_y,
                    p[0] - centre_x
                )
            )

            tableau = []

            for i, (px, py) in enumerate(sommets):

                z = c1 * px + c2 * py

                tableau.append({
                    "Sommet": chr(65 + i) if i < 26 else f"S{i+1}",
                    "x1": round(px, 4),
                    "x2": round(py, 4),
                    "Z": round(z, 4)
                })

            st.dataframe(
                tableau,
                use_container_width=True
            )

            st.caption(
                "Tableau des intersections admissibles "
                "des contraintes et des axes."
            )

        else:

            st.warning("Aucun sommet admissible n'a été trouvé.")

        # ------------------------------------------
        # 6. REPRESENTATION GRAPHIQUE
        # ------------------------------------------

        st.header("6. Représentation graphique")

        fig, ax = plt.subplots(figsize=(10, 7))

        valeurs_x = (
            [p[0] for p in sommets]
            if sommets else [valeur_x1]
        )

        valeurs_y = (
            [p[1] for p in sommets]
            if sommets else [valeur_x2]
        )

        xmax = max(
            100,
            max(valeurs_x) * 1.4,
            valeur_x1 * 1.4
        )

        ymax = max(
            100,
            max(valeurs_y) * 1.4,
            valeur_x2 * 1.4
        )

        xmax = min(xmax, 100000)
        ymax = min(ymax, 100000)

        x = np.linspace(0, xmax, 500)

        # Tracé des contraintes
        for i, (a, b, signe, d) in enumerate(contraintes):

            if abs(b) > 1e-10:

                y = (d - a * x) / b

                masque = (y >= 0) & (y <= ymax)

                ax.plot(
                    x[masque],
                    y[masque],
                    label=f"C{i+1}: {a}x1 + {b}x2 {signe} {d}"
                )

            elif abs(a) > 1e-10:

                ax.axvline(
                    d / a,
                    label=f"C{i+1}: {a}x1 {signe} {d}"
                )

        # Région réalisable
        if len(sommets) >= 3:

            polygone = np.array(sommets)

            ax.fill(
                polygone[:, 0],
                polygone[:, 1],
                alpha=0.2,
                label="Région réalisable"
            )

        # Affichage des sommets
        for i, (px, py) in enumerate(sommets):

            nom = chr(65 + i) if i < 26 else f"S{i+1}"

            ax.scatter(
                px,
                py,
                color="red",
                zorder=5
            )

            ax.annotate(
                nom,
                (px, py),
                xytext=(5, 7),
                textcoords="offset points"
            )

        # Solution optimale
        ax.scatter(
            valeur_x1,
            valeur_x2,
            color="green",
            marker="*",
            s=220,
            label="Solution optimale",
            zorder=6
        )

        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)

        ax.set_xlabel("x1")
        ax.set_ylabel("x2")

        ax.set_title(
            "Représentation graphique du programme linéaire"
        )

        ax.grid(True)
        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

        st.success("L'analyse graphique est terminée.")

    except Exception as e:

        st.error(f"Une erreur est survenue : {e}")

        st.exception(e)
