# Parler à Claude Code

Discutez avec **Claude Code à la voix**, directement depuis PowerShell : vous parlez dans votre
casque, Claude Code vous répond à voix haute, et tout s'affiche aussi à l'écran (votre phrase, sa
réponse, le code, les fichiers qu'il lit).

```
PS C:\Users\moi\mon-projet> parler-claude

Parlez à Claude Code !  Dossier : C:\Users\moi\mon-projet
Autorisations : lecture seule.  Entrée = le faire taire.  Ctrl+C = quitter.

Vous : Qu'est-ce qui ne va pas dans le fichier de configuration ?
Claude : Je regarde ça.
   [Read] C:\Users\moi\mon-projet\config.py
Le problème vient de la fonction de chargement : …
```

- **La conversation** est gérée par **Gradbot** : il repère quand vous avez fini de parler, vous
  laisse couper la parole et enchaîne les tours.
- **L'écoute** (Whisper) et **la voix** (Phonon) tournent **sur votre PC** : pas de clé Gradium,
  rien à payer.
- **Le cerveau, c'est votre Claude Code**, avec votre compte habituel : il garde la conversation,
  lit vos fichiers et peut les modifier si vous l'y autorisez.

---

## Ce qu'il faut

- Un **PC Windows 10 ou 11** (pas besoin de carte graphique).
- **Claude Code installé et connecté** : dans PowerShell, `claude --version` doit afficher un
  numéro de version, et `claude` doit démarrer sans vous demander de vous connecter.
- Un **casque avec micro** (conseillé ; avec des haut-parleurs, voir « Le son » plus bas).
- Un **compte Hugging Face** gratuit, pour télécharger la voix Phonon (voir l'étape 2).
- Environ 1 Go d'espace disque.

## Étape 1 : télécharger

Sur la page GitHub du projet, choisissez la branche **claude-a-la-voix**, bouton vert **Code**,
puis **Download ZIP** (le dépôt est privé : il faut être connecté à un compte qui y a accès).
Extrayez le ZIP où vous voulez, par exemple dans `Documents\parler-claude`.

## Étape 2 : l'accès à la voix Phonon (gratuit, une seule fois)

Phonon est une voix française libre de Gradium, mais son téléchargement est « protégé » :

1. Créez un compte sur [huggingface.co](https://huggingface.co/join) (ou utilisez celui du
   *Directeur de mémoire* si vous l'avez déjà).
2. Ouvrez [huggingface.co/gradium/phonon-40m-fr](https://huggingface.co/gradium/phonon-40m-fr) et
   cliquez sur le bouton pour **accepter les conditions**.
3. Ouvrez [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), **Create new
   token**, type **Read**, puis copiez le jeton (il commence par `hf_`).
4. Ouvrez **`config.yaml`** (dans le dossier extrait) avec le Bloc-notes et collez le jeton entre
   les apostrophes : `jeton_huggingface: 'hf_...'`. Enregistrez.

Ne partagez jamais ce jeton (ni dans un message, ni sur GitHub) : il est personnel.

## Étape 3 : installer (une seule fois)

Double-cliquez sur **`installer.bat`** et attendez **« Installation terminée ! »** (5 à 15
minutes). Si Windows affiche « Windows a protégé votre ordinateur » : **Informations
complémentaires**, puis **Exécuter quand même**.

L'installation met en place Python, Gradbot, l'écoute Whisper (environ 500 Mo) et la voix Phonon
(environ 200 Mo), et crée la commande **`parler-claude`**.

## Étape 4 : parler à Claude Code

1. Ouvrez **PowerShell** (ou le Terminal Windows) **dans le dossier de votre projet** :
   `cd C:\chemin\de\mon-projet`.
2. Tapez **`parler-claude`** puis Entrée.
3. Après quelques secondes, Claude dit **« Je t'écoute. »** : parlez normalement, puis marquez
   une courte pause. Il répond à voix haute.

- **Entrée** (sans rien taper) : Claude se tait et arrête ce qu'il est en train de faire.
- **Ctrl+C** : quitter.
- Si la commande `parler-claude` n'est pas reconnue, fermez et rouvrez PowerShell. Sinon,
  utilisez `parler-claude.bat` du dossier d'installation (en glissant le dossier de votre projet
  dessus, ou en le lançant depuis le dossier du projet).

### Les options

```
parler-claude                  lecture seule (ou ce que dit config.yaml)
parler-claude --modifications  il peut aussi modifier et créer des fichiers du projet
parler-claude --tout           il fait tout sans demander, commandes comprises
parler-claude --reprendre      reprend la dernière conversation de ce dossier
parler-claude --modele sonnet  un autre modèle (sonnet ou haiku répondent plus vite)
parler-claude --lister-audio   les micros et écouteurs du PC
```

Les options se combinent : `parler-claude --modifications --reprendre`.

---

## Ce que Claude Code a le droit de faire

À la voix, personne ne peut cliquer sur « Autoriser » quand Claude Code demande la permission.
Vous choisissez donc à l'avance ce qu'il peut faire ; **le reste est refusé automatiquement**, le
refus s'affiche à l'écran et Claude vous le dit.

| Réglage | Il peut… | Il ne peut pas… |
|---|---|---|
| **lecture** (par défaut) | lire, chercher, expliquer ; `git status`, `diff`, `log`, `show`, `branch` | modifier un fichier, lancer une commande |
| **modifications** | tout ce qui précède, et modifier ou créer des fichiers du projet | lancer des commandes |
| **tout** | tout, sans demander | — (à utiliser seulement si vous savez ce que vous faites) |

Pour permettre quelques commandes précises (par exemple lancer les tests), ajoutez-les dans
`config.yaml` : `commandes_autorisees: ['Bash(npm test:*)', 'Bash(python -m pytest:*)']`.

## Ce qui reste sur votre PC, et ce qui n'y reste pas

- **Votre voix ne quitte pas le PC** : elle est transcrite par Whisper sur votre processeur. La voix
  de Claude est fabriquée par Phonon, elle aussi sur votre PC.
- **Le texte de vos phrases** part vers Claude Code, exactement comme si vous l'aviez tapé, avec
  votre compte Claude habituel (et compte dans vos limites d'utilisation).

## Réglages (`config.yaml`)

Ouvrez `config.yaml` (dossier d'installation) avec le Bloc-notes. Les plus utiles :

- `claude: autorisation:` le réglage par défaut (`'lecture'`, `'modifications'` ou `'tout'`) ;
- `claude: modele:` `'sonnet'` ou `'haiku'` pour des réponses plus rapides ;
- `claude: consignes_en_plus:` par exemple `'Tutoie-moi et sois bref.'` ;
- `ecoute: pause_fin_de_phrase_s:` augmentez (1.3, 1.6…) si Claude vous coupe pendant que vous
  réfléchissez ;
- `ecoute: vocabulaire:` les noms propres de votre projet, pour que Whisper les comprenne ;
- `ecoute: modele_whisper:` `'medium'` comprend mieux mais est plus lent ;
- `voix: nom:` une autre voix Phonon (la liste s'affiche à l'installation) ; `voix: vitesse:`.

### Le son

Par défaut, **le micro est coupé pendant que Claude parle** : sinon, avec des haut-parleurs, il
s'entendrait lui-même et se couperait la parole. Appuyez sur **Entrée** pour le faire taire.

Avec un **casque**, mettez `couper_micro_quand_claude_parle: false` dans `config.yaml` : vous
pourrez alors lui couper la parole simplement en parlant (« Stop, attends… »).

Le micro et les écouteurs utilisés sont ceux choisis dans Windows. Pour en choisir d'autres :
`parler-claude --lister-audio`, puis indiquez un morceau de leur nom dans `config.yaml`
(`son: micro:` et `son: ecouteurs:`).

## Si quelque chose ne va pas

| Message | Que faire |
|---|---|
| « Claude Code est introuvable » | Vérifiez `claude --version` dans PowerShell. Sinon, indiquez son emplacement dans `config.yaml` (`claude: chemin:`). |
| « Téléchargement de la voix Phonon refusé » | Refaites l'étape 2 (conditions acceptées avec le même compte que le jeton), puis relancez `installer.bat`. |
| « Aucun micro ou haut-parleur utilisable » | Branchez le casque, choisissez-le dans les paramètres de son de Windows, puis relancez. |
| Claude ne répond pas, ou « Désolé, je n'arrive pas à joindre Claude Code » | Lancez `claude` seul dans PowerShell pour vérifier qu'il est connecté. Le détail technique est dans `journal-claude.txt` (dossier d'installation). |
| Claude vous coupe pendant que vous réfléchissez | Augmentez `pause_fin_de_phrase_s` dans `config.yaml`. |
| Il comprend mal certains mots | Ajoutez-les dans `vocabulaire`, ou passez à `modele_whisper: 'medium'`. |

---

## Pour les curieux : comment ça marche

```
 micro ──► Gradbot ──► écoute locale (Silero + Whisper) ──► « votre phrase »
                │
                ├──► pont « compatible OpenAI » ──► Claude Code (claude -p, une seule session)
                │                                          │
                │                ◄── réponse mot à mot ────┘  (affichée en entier dans le terminal)
                │
 écouteurs ◄────┴── voix locale (Phonon) ◄── texte filtré : sans code, sans Markdown
```

- Gradbot est fait pour le service en ligne de Gradium. Un petit **serveur local** lui fournit, à
  la même adresse, l'écoute et la voix sur votre PC (même principe que pour AlloIA).
- Gradbot croit parler à un modèle de langage ordinaire : un **pont** transmet en fait votre phrase
  à Claude Code. Celui-ci tourne en continu en arrière-plan (`claude -p --input-format stream-json`),
  ce qui évite de le redémarrer à chaque phrase. Votre phrase passe par son entrée standard, jamais
  par une ligne de commande.
- Pendant que Claude travaille (lire un fichier, chercher…), la voix l'annonce brièvement (« Je lis
  README.md. ») pour que vous ne restiez pas dans le silence.
- Si vous lui coupez la parole, Claude Code est interrompu proprement (il garde ce qu'il a fait), et
  reçoit votre phrase complétée.
- Les réponses sont faites pour l'oral : des consignes demandent à Claude des phrases courtes, sans
  Markdown, et de ne jamais dicter de code ; un filtre retire en plus de la voix les blocs de code,
  tableaux, liens et chemins complets (ils restent affichés à l'écran).

```
config.yaml            vos réglages
installer.bat          installation (Python, Gradbot, Whisper, Phonon, commande parler-claude)
parler-claude.bat      lancement sans la commande (glissez le dossier du projet dessus)
claude_voix/
  __main__.py          démarrage et options de parler-claude
  claude_code.py       Claude Code en arrière-plan (autorisations, tours de parole, interruption)
  pont.py              l'adresse « compatible OpenAI » que Gradbot interroge
  filtre_voix.py       ce qui est lu à voix haute (sans code ni Markdown)
  seance.py            la session Gradbot (micro, écouteurs)
  serveur_voix.py      l'écoute et la voix locales, au format de Gradium
  moteurs.py           Whisper, Silero et Phonon
  audio.py             le micro et les écouteurs du PC
tests/                 tests automatiques (avec un faux Claude Code)
```

## Licences et crédits

- [Gradbot](https://pypi.org/project/gradbot/) (Gradium) : MIT ou Apache 2.0.
- [Phonon 40M](https://huggingface.co/gradium/phonon-40m-fr) (Gradium) : **CC BY-NC 4.0**, gratuit
  pour un **usage non commercial**.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) et les modèles Whisper d'OpenAI : MIT.
- [Silero VAD](https://github.com/snakers4/silero-vad) : MIT.
- [Claude Code](https://code.claude.com) : soumis aux conditions d'utilisation d'Anthropic, avec
  votre propre compte.
