"""The texts of the two quick pages and the block picker (design note 22.9), in both languages.

Merged into :data:`qrlab_app.strings.STRINGS`; the rules are the same: the same keys and the same
placeholders in both languages.
"""

from __future__ import annotations

__all__ = ["SIMPLE_EN", "SIMPLE_IT"]

SIMPLE_EN = {
    # the pages
    "nav.try": "Try a portfolio",
    "nav.compare": "Compare",
    "nav.try.question": "Move the weights, press Calculate, read the four answers.",
    "nav.compare.question": "Which portfolio do I prefer? Side by side, over the same months.",
    "help.nav.try": (
        "Choose how much goes into each building block, then press Calculate. The four buttons "
        "are four questions: how it did, how much you could lose, what a crash would do, and "
        "whether you reach a goal. Each answer comes from the same analyses as the other "
        "pages, on the same data."
    ),
    "help.nav.compare": (
        "In brief: tick up to four of your portfolios. Every row is one number, the same for "
        "all, over the months all your building blocks share. Every analysis: the main numbers "
        "of each analysis of the project, with its full table. The project: the building "
        "blocks, up to three protected sleeves (a block held with puts or a collar), up to six "
        "candidates and the analyses to run on them all. The more portfolios you try, the more "
        "the best one owes to luck."
    ),
    "settings.open_other": "Open another folder\N{HORIZONTAL ELLIPSIS}",
    "settings.folder": "Working folder",
    # opening a folder
    "home.inside": "{chosen} is part of a working folder, so that one was opened: {path}",
    "home.not_workspace": (
        "{folder} is not a working folder. Make it one? Four folders will be added inside it: "
        "configs, data, portfolios and results."
    ),
    "home.left_alone": "{folder} was left as it is.",
    "error.not_workspace": "{folder} is not a working folder.",
    # screens that open on something
    "screen.first_run": "Never run yet: check the settings, then press Run.",
    "screen.nothing_title": "Nothing here yet.",
    "screen.nothing_yet": "Start from an example already filled in, then change what you like.",
    "portfolio.first_title": "Here go the funds you really own.",
    "portfolio.first_text": (
        "Make a portfolio, then add its funds and transactions: the program works out returns, "
        "costs and risks. To play with weights without owning anything, use the page Try a "
        "portfolio."
    ),
    # the picker
    "blocks.search": "Search: shares, Italy, bonds, EUR\N{HORIZONTAL ELLIPSIS}",
    "blocks.list": "Building blocks",
    "blocks.columns": "Building block|Currency|Since",
    "blocks.group": "{title} ({count})",
    "blocks.group_some": "{title} ({chosen} of {count} chosen)",
    "blocks.nothing": "No building block matches the search.",
    "blocks.add_title": "Add building blocks",
    "blocks.add_hint": (
        "A building block is an index, such as world shares or ten-year government bonds. "
        "Since is the first year of its data: a young block shortens the history of all."
    ),
    "blocks.add": "Add",
    "blocks.cancel": "Cancel",
    # the start
    "simple.start": "Start from one of these portfolios, then change it as you like.",
    "simple.start_note": "They are invented examples to play with, not advice.",
    "simple.start_here": "Start here",
    "simple.project_name": "my-portfolios",
    "simple.mix_part": "{weight} {name}",
    # the portfolio
    "simple.portfolio": "Portfolio",
    "simple.new": "New",
    "simple.copy": "A copy of this one",
    "simple.rename": "Rename\N{HORIZONTAL ELLIPSIS}",
    "simple.rename_ask": "New name for {name}:",
    "simple.delete": "Delete",
    "simple.delete_ask": "Delete the portfolio {name} from this project?",
    "simple.last_one": "This is the only portfolio: make another one before deleting it.",
    "simple.add_block": "Add a building block\N{HORIZONTAL ELLIPSIS}",
    "simple.remove_block": "Take {name} out of the portfolio",
    "simple.weight_of": "Weight of {name}",
    "simple.full": "Total 100%",
    "simple.short": "{points} to go to reach 100%",
    "simple.over": "{points} too many: the total must be 100%",
    "simple.no_weights": "Give the building blocks a weight.",
    "simple.from_funds": (
        "These are your funds, as My funds describes them: make a copy to change the weights."
    ),
    "simple.calculate": "Calculate",
    "simple.calculate_tip": "Runs what changed since the last time, and nothing else.",
    "simple.stop": "Stop",
    "simple.other_not_full": "The portfolio {name} does not add up to 100%: fix it or delete it.",
    "simple.working": "Calculating: {done} of {count} done\N{HORIZONTAL ELLIPSIS}",
    "simple.up_to_date": "Everything is up to date.",
    "simple.stopped": "Stopped. Press Calculate to go on.",
    "simple.failed": "{name} could not be calculated: {error}",
    "simple.missing": "{count} data files are missing. They come from the official sites.",
    "simple.download": "Download them ({count})",
    "simple.period": "Calculated from {start} to {end} ({years} years).",
    "simple.limited": "The history is this short because of: {names}.",
    "simple.tried": (
        "Portfolios tried here so far: {count}. The best of many owes something to luck."
    ),
    "simple.assumptions": "What is assumed",
    "simple.notice": "Analytics, not investment advice.",
    "simple.notes": (
        "{name} has notes written by hand among its values: this change rewrites the file "
        "without them. The notes at the top stay. Go on?"
    ),
    "simple.bad_project": (
        "The project {name} cannot be changed here: correct it on the Portfolio Lab page."
    ),
    # the questions
    "simple.q.past": "How did it do?",
    "simple.q.loss": "How much could I lose?",
    "simple.q.crash": "And if markets crash?",
    "simple.q.goal": "Will I reach my goal?",
    "simple.not_run": "Press Calculate to see the answer.",
    "simple.not_applicable": (
        "This portfolio holds a protection this question does not cover: see the Portfolio "
        "Lab page."
    ),
    "simple.run_failed": "The last calculation failed. Press Calculate to try again.",
    "simple.stale": "The portfolio has changed: press Calculate to bring this up to date.",
    "simple.newer_data": "Newer data has been downloaded since: press Calculate to include it.",
    "simple.details": "All the details",
    "simple.details_title": "{name}: all the details",
    "simple.goal_amount": "Your goal",
    "simple.goal_today": "You have today",
    "simple.goal_monthly": "You save each month",
    "simple.goal_years": "Years",
    "simple.goal_note": "All in today's money. The monthly saving grows with inflation.",
    "simple.goal_custom": (
        "This project has a savings plan of its own, set on the Portfolio Lab page: it is "
        "used as it is."
    ),
    "simple.accessible_bar": "{label}: {value}",
    # comparing
    "compare.choose": "Portfolios to compare (up to {count})",
    "compare.none": "Here your portfolios stand side by side: make the first one.",
    "compare.to_run": "Some numbers are missing or out of date: press Calculate.",
    "compare.goal_flat": "Every portfolio has the same chance of reaching the goal: this goal "
    "does not tell them apart.",
    "compare.goal_raise": "Try a higher goal: {amount}",
    "compare.goal_lower": "Try a lower goal: {amount}",
    "compare.number": "Number",
    "compare.chart": "How the same sum would have grown in each portfolio",
    "compare.no_chart": "The histories do not cover the same months yet: press Calculate.",
    "compare.caution": (
        "No portfolio here is the best one: the past is one history only, and the simulated "
        "futures are a model."
    ),
    # data in words
    "compare.other_dates": (
        "One of these histories has months another one does not have: the chart covers the months "
        "they share, each number its own whole history."
    ),
    # the versions, the working folder, Home and the guide (design note 22.15)
    "version.label": "Version of the app",
    "version.simple": "Easy",
    "version.nerd": "Nerd",
    "version.simple_tip": "The pages you need to try and compare portfolios.",
    "version.nerd_tip": "Every page, every setting and the files behind them.",
    "folder.none": "No folder open",
    "folder.button": "Working folder: {name}",
    "folder.tip": "It keeps your funds, portfolios, data and results.",
    "folder.explorer": "Show it in Explorer",
    "folder.what": "What is this?",
    "home.start": "Let's begin",
    "home.start_text": (
        "The app keeps everything in a folder of yours, the working folder: your funds, the "
        "portfolios you try, the market data and the results. Nothing leaves this computer, and "
        "the folder is yours to move or copy."
    ),
    "home.step1": "Choose a folder",
    "home.step1_text": "A new one, one you already have, or the examples to look around.",
    "home.step2": "Try a portfolio",
    "home.step2_text": "Start from an invented one, move the weights and press Calculate.",
    "home.step3": "Compare",
    "home.step3_text": "Up to four side by side: how they did, how far they fell, your goal.",
    "home.projects": "Change project",
    "home.empty": "No portfolio yet",
    "home.empty_text": "Start from an invented one: its numbers will appear here.",
    "home.ready": "Your portfolios, ready to calculate.",
    "home.col_return": "A year",
    "home.col_fall": "Worst fall",
    "home.col_goal": "Reaches {goal}",
    "home.goal": "the goal",
    "home.caution": "The past is one history only; the chance comes from simulated futures.",
    "home.compare": "Compare in detail",
    "home.try": "Try a portfolio",
    "home.try_text": "Move the weights and see what changes.",
    "home.funds": "Enter my funds",
    "home.funds_text": "The ones you own, with what you bought and sold.",
    "home.crash": "What if markets crash?",
    "home.crash_text": "The same portfolio through a crisis.",
    "home.data_age": "Market data updated {age}.",
    "nav.guide": "How it works",
    "nav.guide.question": "The parts of the app in plain words, and where to find them.",
    "help.nav.guide": "What the working folder, a project, a report and the data are.",
    "guide.go": "Go to {page}",
    "guide.folder": "The working folder",
    "guide.folder_text": (
        "A normal folder on your computer where the app keeps everything: your funds, the "
        "projects, the data and the results. You can have more than one, for example one with "
        "your real funds and one to play in. Its name is at the top on the left: click it to "
        "open another one."
    ),
    "guide.funds": "My funds",
    "guide.funds_text": (
        "The funds you really own, with what you bought and sold. The app works out returns, "
        "costs, taxes and risks. They stay in the working folder, on this computer."
    ),
    "guide.try": "Trying a portfolio",
    "guide.try_text": (
        "You own nothing here: you choose how much goes into each building block, an index such "
        "as world shares, and see how it did, how far it fell, what a crash would do and "
        "whether it reaches your goal."
    ),
    "guide.project": "A project",
    "guide.project_text": (
        "A group of up to six portfolios compared under the same rules: same months, same "
        "currency, same costs, same goal. That is why their numbers can stand side by side."
    ),
    "guide.report": "The report",
    "guide.report_text": (
        "A document about the funds you own, on one date: what is inside them, how they did and "
        "what they cost. It can be printed or saved."
    ),
    "guide.data": "The data",
    "guide.data_text": (
        "Prices, rates and inflation come from official sites, free of charge, with their "
        "source and date. When a file is missing the page says so and offers to download it."
    ),
    "guide.versions": "Easy or Nerd",
    "guide.versions_text": (
        "The switch at the bottom on the left. Easy shows the pages to try and compare "
        "portfolios; Nerd adds every analysis, every setting and the files behind them. The "
        "numbers are the same, and nothing is lost when you switch."
    ),
    "guide.trust": "How far to trust the numbers",
    "guide.trust_text": (
        "The past happened once, and the future is simulated with a model: the answers are "
        "ranges, not promises. The more portfolios you try, the more the best one owes to luck. "
        "This is analysis, not investment advice."
    ),
    "data.source_line": "{source} ({count})",
    "data.by_source": "Source and dataset|Updated|Read by|Terms of use",
    "data.pieces": "{name}: {count} files",
    "data.blocks": "{count} blocks",
    "data.unused_one": "1 more file not used by an analysis yet",
    "data.unused": "{count} more files not used by an analysis yet",
    "data.unused_tip": "Stored with their provenance, ready for analyses to come.",
    "unit.points": "{value} points",
}

SIMPLE_IT = {
    "nav.try": "Prova un portafoglio",
    "nav.compare": "Confronta",
    "nav.try.question": "Sposta i pesi, premi Calcola, leggi le quattro risposte.",
    "nav.compare.question": "Quale portafoglio preferisco? Fianco a fianco, sugli stessi mesi.",
    "help.nav.try": (
        "Scegli quanto mettere in ogni mattone, poi premi Calcola. I quattro pulsanti sono "
        "quattro domande: come è andato, quanto potresti perdere, cosa farebbe un crollo, e se "
        "arrivi a un obiettivo. Ogni risposta viene dalle stesse analisi delle altre "
        "pagine, sugli stessi dati."
    ),
    "help.nav.compare": (
        "In breve: spunta fino a quattro dei tuoi portafogli. Ogni riga è un numero, lo stesso "
        "per tutti, sui mesi che tutti i tuoi mattoni hanno in comune. Tutte le analisi: i "
        "numeri principali di ogni analisi del progetto, con la tabella completa. Il progetto: "
        "i mattoni, fino a tre sleeve protette (un mattone detenuto con put o un collar), fino "
        "a sei candidati e le analisi da eseguire su tutti. Più portafogli provi, più il "
        "migliore deve alla fortuna."
    ),
    "settings.open_other": "Apri un'altra cartella\N{HORIZONTAL ELLIPSIS}",
    "settings.folder": "Cartella di lavoro",
    "home.inside": "{chosen} fa parte di una cartella di lavoro, quindi ho aperto quella: {path}",
    "home.not_workspace": (
        "{folder} non è una cartella di lavoro. Vuoi che lo diventi? Dentro verranno aggiunte "
        "quattro cartelle: configs, data, portfolios e results."
    ),
    "home.left_alone": "{folder} è rimasta com'era.",
    "error.not_workspace": "{folder} non è una cartella di lavoro.",
    "screen.first_run": "Mai eseguita: controlla le impostazioni, poi premi Esegui.",
    "screen.nothing_title": "Qui non c'è ancora niente.",
    "screen.nothing_yet": "Parti da un esempio già compilato, poi cambia quello che vuoi.",
    "portfolio.first_title": "Qui vanno i fondi che possiedi davvero.",
    "portfolio.first_text": (
        "Crea un portafoglio, poi aggiungi fondi e movimenti: il programma calcola rendimenti, "
        "costi e rischi. Per giocare con i pesi senza possedere nulla usa la pagina Prova un "
        "portafoglio."
    ),
    "blocks.search": "Cerca: azioni, Italia, titoli, EUR\N{HORIZONTAL ELLIPSIS}",
    "blocks.list": "Mattoni",
    "blocks.columns": "Mattone|Valuta|Dal",
    "blocks.group": "{title} ({count})",
    "blocks.group_some": "{title} ({chosen} scelti su {count})",
    "blocks.nothing": "Nessun mattone corrisponde alla ricerca.",
    "blocks.add_title": "Aggiungi mattoni",
    "blocks.add_hint": (
        "Un mattone è un indice, come le azioni di tutto il mondo o i titoli di Stato a dieci "
        "anni. Dal è il primo anno dei suoi dati: un mattone giovane accorcia la storia di tutti."
    ),
    "blocks.add": "Aggiungi",
    "blocks.cancel": "Annulla",
    "simple.start": "Parti da uno di questi portafogli, poi cambialo come vuoi.",
    "simple.start_note": "Sono esempi inventati per provare, non consigli.",
    "simple.start_here": "Parti da qui",
    "simple.project_name": "i-miei-portafogli",
    "simple.mix_part": "{weight} {name}",
    "simple.portfolio": "Portafoglio",
    "simple.new": "Nuovo",
    "simple.copy": "Una copia di questo",
    "simple.rename": "Rinomina\N{HORIZONTAL ELLIPSIS}",
    "simple.rename_ask": "Nuovo nome per {name}:",
    "simple.delete": "Elimina",
    "simple.delete_ask": "Eliminare il portafoglio {name} da questo progetto?",
    "simple.last_one": "È l'unico portafoglio: creane un altro prima di eliminarlo.",
    "simple.add_block": "Aggiungi un mattone\N{HORIZONTAL ELLIPSIS}",
    "simple.remove_block": "Togli {name} dal portafoglio",
    "simple.weight_of": "Peso di {name}",
    "simple.full": "Totale 100 %",
    "simple.short": "Mancano {points} per arrivare a 100 %",
    "simple.over": "{points} di troppo: il totale deve fare 100 %",
    "simple.no_weights": "Dai un peso ai mattoni.",
    "simple.from_funds": (
        "Questi sono i tuoi fondi, come descritti in I miei fondi: fai una copia per cambiare i "
        "pesi."
    ),
    "simple.calculate": "Calcola",
    "simple.calculate_tip": "Esegue ciò che è cambiato dall'ultima volta, e nient'altro.",
    "simple.stop": "Ferma",
    "simple.other_not_full": (
        "Il portafoglio {name} non arriva a 100 % esatto: correggilo o eliminalo."
    ),
    "simple.working": "Sto calcolando: {done} su {count} finiti\N{HORIZONTAL ELLIPSIS}",
    "simple.up_to_date": "È tutto aggiornato.",
    "simple.stopped": "Fermato. Premi Calcola per riprendere.",
    "simple.failed": "{name} non è stato calcolato: {error}",
    "simple.missing": "Mancano {count} file di dati. Vengono dai siti ufficiali.",
    "simple.download": "Scaricali ({count})",
    "simple.period": "Calcolato da {start} a {end} ({years} anni).",
    "simple.limited": "La storia è così corta per via di: {names}.",
    "simple.tried": (
        "Portafogli provati qui finora: {count}. Il migliore fra tanti deve qualcosa alla fortuna."
    ),
    "simple.assumptions": "Cosa si dà per scontato",
    "simple.notice": "Analisi, non consulenza finanziaria.",
    "simple.notes": (
        "{name} ha note scritte a mano in mezzo ai valori: questa modifica riscrive il file "
        "senza. Le note in cima restano. Vado avanti?"
    ),
    "simple.bad_project": (
        "Il progetto {name} non si può modificare da qui: correggilo nella pagina Portfolio Lab."
    ),
    "simple.q.past": "Come è andato?",
    "simple.q.loss": "Quanto posso perdere?",
    "simple.q.crash": "E se i mercati crollano?",
    "simple.q.goal": "Arrivo all'obiettivo?",
    "simple.not_run": "Premi Calcola per vedere la risposta.",
    "simple.not_applicable": (
        "Questo portafoglio ha una protezione che questa domanda non copre: vedi la pagina "
        "Portfolio Lab."
    ),
    "simple.run_failed": "L'ultimo calcolo non è riuscito. Premi Calcola per riprovare.",
    "simple.stale": "Il portafoglio è cambiato: premi Calcola per aggiornare questa risposta.",
    "simple.newer_data": "Da allora sono arrivati dati più recenti: premi Calcola per usarli.",
    "simple.details": "Tutti i dettagli",
    "simple.details_title": "{name}: tutti i dettagli",
    "simple.goal_amount": "Il tuo obiettivo",
    "simple.goal_today": "Oggi hai",
    "simple.goal_monthly": "Risparmi ogni mese",
    "simple.goal_years": "Anni",
    "simple.goal_note": "Tutto a prezzi di oggi. Il risparmio mensile cresce con l'inflazione.",
    "simple.goal_custom": (
        "Questo progetto ha un piano di risparmio suo, impostato nella pagina Portfolio Lab: viene "
        "usato così com'è."
    ),
    "simple.accessible_bar": "{label}: {value}",
    "compare.choose": "Portafogli da confrontare (fino a {count})",
    "compare.none": "Qui i tuoi portafogli stanno fianco a fianco: crea il primo.",
    "compare.to_run": "Alcuni numeri mancano o non sono aggiornati: premi Calcola.",
    "compare.goal_flat": "Tutti i portafogli hanno la stessa probabilità di arrivare "
    "all'obiettivo: così l'obiettivo non li distingue.",
    "compare.goal_raise": "Prova con un obiettivo più alto: {amount}",
    "compare.goal_lower": "Prova con un obiettivo più basso: {amount}",
    "compare.number": "Numero",
    "compare.chart": "Come sarebbe cresciuta la stessa somma in ogni portafoglio",
    "compare.no_chart": "Le storie non coprono ancora gli stessi mesi: premi Calcola.",
    "compare.caution": (
        "Nessun portafoglio qui è il migliore: il passato è una storia sola, e i futuri simulati "
        "sono un modello."
    ),
    "compare.other_dates": (
        "Una di queste storie ha mesi che un'altra non ha: il grafico copre i mesi in comune, "
        "ogni numero tutta la sua storia."
    ),
    # le versioni, la cartella di lavoro, la Home e la guida (nota di design 22.15)
    "version.label": "Versione dell'app",
    "version.simple": "Semplice",
    "version.nerd": "Nerd",
    "version.simple_tip": "Le pagine che servono per provare e confrontare portafogli.",
    "version.nerd_tip": "Tutte le pagine, tutte le impostazioni e i file che ci sono dietro.",
    "folder.none": "Nessuna cartella aperta",
    "folder.button": "Cartella di lavoro: {name}",
    "folder.tip": "Contiene i tuoi fondi, i portafogli, i dati e i risultati.",
    "folder.explorer": "Mostrala in Esplora file",
    "folder.what": "Che cos'è?",
    "home.start": "Cominciamo",
    "home.start_text": (
        "L'app tiene tutto in una cartella tua, la cartella di lavoro: i tuoi fondi, i "
        "portafogli che provi, i dati di mercato e i risultati. Niente esce da questo computer, "
        "e la cartella puoi spostarla o copiarla come vuoi."
    ),
    "home.step1": "Scegli una cartella",
    "home.step1_text": "Una nuova, una che hai già, oppure gli esempi per dare un'occhiata.",
    "home.step2": "Prova un portafoglio",
    "home.step2_text": "Parti da uno inventato, sposta i pesi e premi Calcola.",
    "home.step3": "Confronta",
    "home.step3_text": "Fino a quattro fianco a fianco: come sono andati, quanto sono scesi, "
    "l'obiettivo.",
    "home.projects": "Cambia progetto",
    "home.empty": "Ancora nessun portafoglio",
    "home.empty_text": "Parti da uno inventato: i suoi numeri compariranno qui.",
    "home.ready": "I tuoi portafogli, pronti da calcolare.",
    "home.col_return": "All'anno",
    "home.col_fall": "Caduta peggiore",
    "home.col_goal": "Raggiunge {goal}",
    "home.goal": "l'obiettivo",
    "home.caution": "Il passato è una storia sola; la probabilità viene da futuri simulati.",
    "home.compare": "Confronta nel dettaglio",
    "home.try": "Prova un portafoglio",
    "home.try_text": "Sposta i pesi e guarda cosa cambia.",
    "home.funds": "Inserisci i miei fondi",
    "home.funds_text": "Quelli che possiedi, con acquisti e vendite.",
    "home.crash": "E se i mercati crollano?",
    "home.crash_text": "Lo stesso portafoglio dentro una crisi.",
    "home.data_age": "Dati di mercato aggiornati {age}.",
    "nav.guide": "Come funziona",
    "nav.guide.question": "Le parti dell'app in parole semplici, e dove trovarle.",
    "help.nav.guide": "Che cosa sono la cartella di lavoro, un progetto, un report e i dati.",
    "guide.go": "Vai a {page}",
    "guide.folder": "La cartella di lavoro",
    "guide.folder_text": (
        "Una normale cartella del tuo computer in cui l'app tiene tutto: i tuoi fondi, i "
        "progetti, i dati e i risultati. Puoi averne più di una, per esempio una con i tuoi "
        "fondi veri e una per giocare. Il suo nome è in alto a sinistra: cliccalo per aprirne "
        "un'altra."
    ),
    "guide.funds": "I miei fondi",
    "guide.funds_text": (
        "I fondi che possiedi davvero, con acquisti e vendite. L'app ne ricava rendimenti, "
        "costi, tasse e rischi. Restano nella cartella di lavoro, su questo computer."
    ),
    "guide.try": "Provare un portafoglio",
    "guide.try_text": (
        "Qui non possiedi niente: scegli quanto mettere in ogni mattone, cioè un indice come le "
        "azioni mondiali, e vedi come è andato, quanto è sceso, cosa farebbe un crollo e se "
        "arriva al tuo obiettivo."
    ),
    "guide.project": "Un progetto",
    "guide.project_text": (
        "Un gruppo di massimo sei portafogli confrontati con le stesse regole: stessi mesi, "
        "stessa valuta, stessi costi, stesso obiettivo. Per questo i loro numeri si possono "
        "mettere fianco a fianco."
    ),
    "guide.report": "Il report",
    "guide.report_text": (
        "Un documento sui fondi che possiedi, a una certa data: cosa c'è dentro, come sono "
        "andati e quanto costano. Si può stampare o salvare."
    ),
    "guide.data": "I dati",
    "guide.data_text": (
        "Prezzi, tassi e inflazione vengono da siti ufficiali, gratuiti, con fonte e data. "
        "Quando manca un file la pagina lo dice e propone di scaricarlo."
    ),
    "guide.versions": "Semplice o Nerd",
    "guide.versions_text": (
        "L'interruttore in basso a sinistra. Semplice mostra le pagine per provare e "
        "confrontare portafogli; Nerd aggiunge tutte le analisi, tutte le impostazioni e i file "
        "che ci sono dietro. I numeri sono gli stessi, e cambiando non si perde niente."
    ),
    "guide.trust": "Quanto fidarsi dei numeri",
    "guide.trust_text": (
        "Il passato è successo una volta sola e il futuro è simulato con un modello: le "
        "risposte sono intervalli, non promesse. Più portafogli provi, più il migliore deve "
        "alla fortuna. Questa è analisi, non consulenza finanziaria."
    ),
    "data.source_line": "{source} ({count})",
    "data.by_source": "Fonte e dataset|Aggiornato|Letto da|Termini d'uso",
    "data.pieces": "{name}: {count} file",
    "data.blocks": "{count} mattoni",
    "data.unused_one": "Un altro file non ancora usato da un'analisi",
    "data.unused": "Altri {count} file non ancora usati da un'analisi",
    "data.unused_tip": "Conservati con la loro provenienza, pronti per le prossime analisi.",
    "unit.points": "{value} punti",
}
