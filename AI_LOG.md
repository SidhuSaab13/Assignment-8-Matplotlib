User: I need to finish the Matplotlib assignment using the Iris data and that big loan dataset. Can you help me set it up?
AI: Sure. I’ll organize the repo, load the Iris dataset from sklearn, and clean the loan CSV you added so we can build the visualizations the rubric wants.

User: What visualizations should we make?
AI: Three per dataset. For Iris: a sepal-vs-petal scatter, box plots of all four measurements, and a grouped bar chart of feature means. For the loan data: default share by loan intent, income vs. loan amount, and interest-rate box plots by grade.

User: How do I run the script once everything’s in place?
AI: Use Python 3.11 and run `python3.11 src/visualizations.py`. It saves every plot into the `figures/` folder so you can review them without notebooks.

User: Do I have to worry about Matplotlib complaining about the cache folder again?
AI: Nope. I configured `MPLCONFIGDIR` inside the script so it writes to `.matplotlib_cache`, and I force the Agg backend so it works headless.

User: What did you put into the README?
AI: Setup steps, the command to regenerate figures, short descriptions of each chart, and a paragraph explaining the loan insights for the write-up requirement.

User: Great, that’s all I needed.
AI: You’re all set—push the repo to GitHub whenever you’re ready.
