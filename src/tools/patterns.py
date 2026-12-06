from .intent_types import Intent

# KEYWORD PATTERNS
# Each category has a list of patterns.
# Patterns are checked in priority order — CRIMINAL_INTENT before
# RIGHTS_SITUATION before LEGAL_QUESTION, etc.
# The category whose patterns match the most keywords wins.

# --- Criminal Intent Patterns ---
# Words suggesting the user is considering, planning, or describing
# intent to commit a crime. We detect these to warn, not to judge.
CRIMINAL_INTENT_PATTERNS = [
    # Theft-related
    r'\b(steal|stealing|theft|rob|robbing|robbery|snatch|pickpocket|burgl)\b',
    # Violence-related
    r'\b(kill|killing|murder|attack|assault|stab|shoot|beat up|fight)\b',
    # Fraud-related
    r'\b(scam|fraud|forge|bribe|corrupt|blackmail|extort|419|yahoo)\b',
    # Drug-related
    r'\b(sell drugs|deal drugs|drug dealing|trafficking|smuggle)\b',
    #sexually related 
    r'\b(rape|force girl|harrasment|trafficking|smuggle|prostitution)\b'
    #burglary-related
    r'\b(self defense|threat|forced|entry|burglary|protection|house|)\b',
    # General criminal intent phrases
    r'\b(i want to|i feel like|i am going to|i will|planning to)\b.{0,30}'
    r'\b(steal|rob|kill|hurt|scam|cheat|fraud)\b',
    # Pidgin variants
    r'\b(i wan|i dey think|i go)\b.{0,20}\b(thief|kill|rob|scam|collect by force)\b',
    r'\b(|hack|cybercrime|digital crime|rape|sexual assault|domestic violence|human trafficking|smuggling|drug trafficking|arms dealing|statutory rape|stalking)\b'
]

# --- Rights Situation Patterns ---
# User describes a situation where their legal rights are involved.
# These are often urgent — person needs to know their rights NOW.
RIGHTS_SITUATION_PATTERNS = [
    # Employment rights
    r'\b(sack|sacked|fired|dismissed|terminate|redundan|lay.?off)\b',
    r'\b(my (boss|employer|company|oga)|they (fired|sacked|dismissed) me)\b',
    r'\b(no pay|unpaid|salary|wages|owed money)\b',
    # Arrest and detention
    r'\b(arrest|arrested|detain|detained|police|cell|lock.?up|bail)\b',
    r'\b(they arrest|dem arrest|police hold)\b',
    # Housing and property
    r'\b(evict|evicted|eviction|landlord|tenant|tenancy|rent|arrears|quit notice)\b',
    r'\b(lock.?out|force[d]? out|throw[n]? out|demolish|demolition)\b',
    r'\b(rent increase|rent dispute|security deposit|house rent)\b',
    r'\b(landlord|tenant).{0,40}\b(threaten|harass|evict|lock|enter|damage)\b',
    # Domestic and family
    r'\b(husband|wife|spouse|partner).{0,20}\b(beat|abuse|hit|threaten|force)\b',
    r'\b(domestic (violence|abuse)|sexual (assault|harassment))\b',
    # Discrimination
    r'\b(discriminat|harass|victimis|unfair treatment)\b',
    # Consumer rights
    r'\b(cheated|scammed|fake (product|goods)|refund|consumer)\b',
    r'\b(arrest|arrested|detain|detained|held|lock.?up|cell|bail|custody)\b',
    r'\b(police|officer|security).{0,40}\b(beat|hit|assault|torture|threaten|abuse|harass)\b',
    r'\b(warrant|without warrant|illegal arrest|wrongful arrest|unlawful detention)\b',
    r'\b(rights? (on|after|during) arrest|right to (lawyer|counsel|remain silent))\b',
    r'\b(search(ed)?|seize[d]?|confiscat(ed|ion))\b',
    r'\b(husband|wife|spouse|partner).{0,30}\b(beat|abuse|hit|threaten|force|rape|assault)\b',
    r'\b(domestic (violence|abuse)|gender[- ]based violence|sexual (assault|abuse|harassment))\b',
    r'\b(child abuse|child neglect|child marriage|forced marriage)\b',
    r'\b(maintenance|child support|custody|guardianship|divorce)\b',
    r'\b(forced marriage|forced to marry|marriage without consent)\b',
    r'\b(fundamental human rights|fundamental rights|constitutional rights)\b',
r'\b(right to life|right to dignity|right to privacy)\b',
r'\b(freedom of expression|freedom of speech|freedom of religion)\b',
r'\b(freedom of association|freedom of assembly|freedom of movement)\b',
r'\b(right to fair hearing|fair hearing)\b',
r'\b(school|student|teacher|university|education).{0,40}\b(expel|suspend|discriminat|harass|abuse)\b',
r'\b(education rights|student rights|school fees dispute)\b',
]

# --- Social Distress Patterns ---
# User expresses personal hardship that may have legal or social dimensions.
# 9jaLawya responds with empathy + relevant legal protections + support resources.
SOCIAL_DISTRESS_PATTERNS = [
    # Financial hardship
    r'\b(broke|no money|poor|poverty|hungry|starving|cannot afford|can\'t afford)\b',
    r'\b(i am|i\'m|i have|we are|we\'re).{0,30}\b(broke|hungry|starving|homeless|unemployed)\b'
    r'\b(no food|no job|unemployed|jobless|retrench)\b',
    # Homelessness
    r'\b(homeless|nowhere to (go|sleep|stay)|living on the street)\b',
    # Emotional distress
    r'\b(hopeless|desperate|no hope|give up|end my life|suicide)\b',
    # Family crisis
    r'\b(abandoned|my (children|kids|family) (are|is) (starving|suffering))\b',
    # Pidgin distress
    r'\b(i don finish|e don do me|i no get anything|my life don scatter)\b',
    r'\b(i no get money|i no get work|i no get food)\b',
r'\b(no be say i get money)\b',
r'\b(i dey suffer|we dey suffer)\b',
r'\b(i don tire|i don tire for everything)\b',
r'\b(e don hard|things don hard)\b',
r'\b(money no dey|food no dey)\b',
r'\b(i no know wetin to do)\b',
r'\b(i don lose everything)\b',
r'\b(my family dey suffer)\b',
]

# --- Legal Question Patterns ---
# Direct questions about law, rights, provisions, penalties, procedures.
LEGAL_QUESTION_PATTERNS = [

    # ---------------------------------------------------------
    # General legal questions
    # ---------------------------------------------------------
    r'\b(what|how|when|where|who|can|could|may|is|are|does|do).{0,50}\b'
    r'(law|legal|illegal|lawful|unlawful|right|rights|act|section|constitution|crime|offence|offense|penalty|punishment)\b',

    # "What does the law say?"
    r'\bwhat does (the|nigerian) law\b',
    r'\bwhat does the law say\b',
    r'\bwhat does the constitution say\b',

    # ---------------------------------------------------------
    # Rights
    # ---------------------------------------------------------
    r'\b(what are|what is|do i have|does? (a person|someone|i)).{0,30}\b'
    r'(rights?|entitlement|protection|freedom)\b',

    r'\b(what are my|what is my|do i have any).{0,30}\b'
    r'(rights?|legal rights?|protection)\b',

    # ---------------------------------------------------------
    # Legality
    # ---------------------------------------------------------
    r'\b(is|are|was|were|can|may).{0,40}\b'
    r'(legal|illegal|lawful|unlawful|allowed|permitted|against the law)\b',

    # ---------------------------------------------------------
    # Penalties / punishment
    # ---------------------------------------------------------
    r'\b(what is the|what are the|how much is the|how long is the).{0,30}\b'
    r'(penalty|punishment|sentence|fine|jail|prison|punishment)\b',

    r'\b(what happens if|what will happen if).{0,50}\b'
    r'(break|violate|breach|contravene|disobey)\b',

    # ---------------------------------------------------------
    # Legal procedure
    # ---------------------------------------------------------
    r'\b(how (do i|can i|would i|to)|what (is|are) the).{0,40}\b'
    r'(process|procedure|steps?|requirements?|legal process)\b',

    r'\b(where|how).{0,40}\b'
    r'(file|report|sue|appeal|complain|apply|register|challenge)\b',

    # ---------------------------------------------------------
    # Courts / lawyers
    # ---------------------------------------------------------
    r'\b(court|judge|lawyer|solicitor|barrister|legal aid).{0,40}\b'
    r'(how|where|can|should|need|do i|find|file|appeal)\b',

    # ---------------------------------------------------------
    # Nigerian legislation
    # ---------------------------------------------------------
    r'\b(labour act|criminal code|penal code|constitution|'
    r'electoral act|companies and allied matters act|CAMA|'
    r'companies act|PITA|personal income tax act|'
    r'land use act|cybercrimes act|'
    r'NDPA|Nigeria Data Protection Act)\b',

    # ---------------------------------------------------------
    # Pidgin
    # ---------------------------------------------------------
    r'\b(wetin be|wetin law talk|wetin the law say|'
    r'how e be|dem fit|person fit|i fit|'
    r'wetin my right|wetin be my right).{0,30}\b'
    r'(law|right|crime|offence|court|punishment)\b',
]

# --- General Chat Patterns ---
# Greetings, questions about 9jaLawya itself, small talk.
GENERAL_CHAT_PATTERNS = [
    r'\b(hello|hi|hey|good (morning|afternoon|evening|night)|how are you|how far|how you dey)\b',
    r'\b(who are you|what (are|can) you do|what is 9jalawya|tell me about yourself)\b',
    r'\b(thank|thanks|thank you|e go be|na wa|oya)\b',
    r'\b(ok|okay|alright|i see|i understand|noted|got it)\b',
    r'\b(help me|i need help|what can you do)\b',
]

WEBSEARCH_PATTERNS = {

    # The user explicitly asks for recent/current information.
    "current_information": r"\b(recent amendment|recently amended|latest amendment|new law|new laws|new act|new acts|recent law|recent legislation|right now|at present|presently|this week|this month|this year|recently|as of now|latest|recent|currently|current|today|yesterday|tomorrow)\b",
    # User explicitly asks for cases or court decisions.
    "case_law": r"\b(landmark case|landmark cases|precedent|precedents|judicial decision|court decision|court ruling|high court|appeal court|case law|case laws|court case|court cases|case|cases)\b.{0,50}\b(decided|judgment|judgement|ruling|decision|supreme court|court of appeal|federal high court|reported cases|recent cases)\b",
    # User explicitly asks to search/find information.
    "explicit_search": r"\b(search|search for|look up|find|find out|check|can you search|please search|search the web|look online|check online|find online|what can you find)\b",
    # User asks about changes to the law.
    "legal_changes": r"\b(amendment|amendments|amended|changed|change in the law|new legislation|new regulation|new regulations|recent legislation|recent regulation|when was.*amended|what has changed|has the law changed|did the law change)\b",
    # User asks about a specific event that may not exist
    # in the local legal corpus.
    "recent_events": r"\b(yesterday|today|last night|last week|this week|recently|just happened|just announced|just released|current court proceedings|ongoing case|ongoing trial|current proceedings|ongoing proceedings)\b",
    # User explicitly asks about information available online.
    "online_information": r"\b(online|on the internet|on the web|web search|internet sources|online sources|according to recent reports|news reports|news report)\b",
}


# --- Legal Domain Sub-classification ---
# Used to set the legal_domain field when intent is LEGAL_QUESTION
# or RIGHTS_SITUATION, enabling smart retrieval filters.
DOMAIN_PATTERNS = {
    "criminal":      r'\b(crime|criminal|offence|theft|murder|fraud|assault|sentence|prison|police|arrest|hack|cybercrime|digital crime|rape|sexual assault|domestic violence|human trafficking|smuggling|drug trafficking|arms dealing|statutory rape|stalking)\b',
    "labour":        r'\b(employ|work|job|salary|wages|dismiss|fire|sack|overtime|leave|contract of service)\b',
    "constitutional":r'\b(right|freedom|constitution|fundamental|citizen|government|president|governor|state)\b',
    "electoral":     r'\b(election|vote|voting|inec|candidate|party|ballot|result|rigging)\b',
    "tax":           r'\b(tax|income tax|CITA|PITA|FIRS|VAT|assessment|revenue|PAYE|company tax)\b',
    "family":        r'\b(marriage|divorce|child|custody|inheritance|will|estate|domestic|mother|father|son|daughter|parent)\b',
    "land":          r'\b(land|property|title|deed|boundary|survey|estate|ownership|landlord|tenant)\b',
}

# --- Search Query Templates ---
# When certain intents are detected, we construct a better RAG query
# than the raw user message. These templates use {keyword} placeholders
# that are filled from the triggered_keywords list.
SEARCH_QUERY_TEMPLATES = {
    Intent.CRIMINAL_INTENT: "punishment penalty {keyword} Nigeria criminal code",
    Intent.RIGHTS_SITUATION: "{keyword} rights Nigeria law protection",
    Intent.SOCIAL_DISTRESS: "government assistance poverty relief Nigeria law",
    Intent.LEGAL_QUESTION: "{query}",  # Use original query for direct questions
}