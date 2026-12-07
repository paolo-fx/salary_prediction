# Réponses aux questions de cadrage (section 2)

1. **Tâche :** classification binaire : revenu annuel `<=50K` ou `>50K` dans Census Adult.
2. **Décision métier :** exemple pédagogique de segmentation statistique ; ne pas utiliser ce modèle pour de véritables décisions d'embauche ou de rémunération.
3. **Métrique principale :** F1-score sur `>50k` ; précision, rappel et accuracy en complément.
4. **Données nécessaires :** les 14 variables Census Adult et la colonne cible `salary`.
5. **Reproductibilité :** seed 42, catalogue OmegaConf, empreinte SHA-256 du fichier source, fichier `uv.lock`, commit Git, splits stratifiés, pipeline complet enregistré.
6. **Du notebook au modèle déployable :** logique modulaire + tests, entraînement, suivi MLflow, modèle enregistré sous alias `candidate`, validation de staging avant tout déploiement réel.
