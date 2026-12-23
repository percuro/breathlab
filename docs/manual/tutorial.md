# First analysis with the demo data

The demo is a small **synthetic** eNose study made by breathlab itself: 24 persons in
two folders (`patients`, `controls`), two measurements each. The numbers are invented
and say nothing about breath; every screen and the report say so.

1. Start breathlab: `uv run breathlab-app` (its own window with the extra `app`, else
   the browser) or `uv run breathlab ui` (the browser).
2. On the start page choose **Try it with demo data** (or run `uv run breathlab demo`
   and open the project it names). breathlab makes the files and the project and opens
   the screen **Data**:
   - a line of what it understood: sensor curves, 48 measurements of 24 persons,
     repeat measurements per occasion;
   - **Files** - what breathlab reads from the file names (person and replicate);
   - **Comparison** - the two folders become the groups `patients` and `controls`;
   - the **data check** - devices, dates and recording lengths per group.
3. Optional: **Look at the data first** shows the data without any model - recording
   quality, the curves, drift over the dates.
4. **Continue to the plan**. The screen **Plan** lists every decision of the analysis
   with its reason and its sources: the representation (the curves), the design, how
   repeats are used, the model (elastic net), the folds, how thorough (the **quick
   check**), and the values no published source gives. The demo has answered them
   itself, so the plan says *Ready to start*. In your own project you answer what is
   open; **Take all proposals** takes what breathlab proposes with a reason.
5. **Start analysis**. The screen **Run** follows the job; **Results** shows, when it is
   done:
   - the **headline** in one sentence: how well breath separated the groups in persons
     the model never saw (the AUC with its 95 % interval);
   - the **evidence** behind it, with warnings - in the demo, for example, that the
     total signal alone separates the groups (the invented pattern raises three
     sensors), a warning you would want to read in a real study;
   - every table and figure, each with its "?".
6. **Open the report in a new tab** or **Download PDF** (needs the extra `pdf`). The
   methods text of the report names every decision of the plan and every value without
   a published source.

From here: change an answer on the Plan, add a [sensitivity variant](guide/sensitivity.md),
or freeze the model and [validate it](guide/validation.md). The words are explained in
the [glossary](generated/glossary.md) and on the help page of the app.
