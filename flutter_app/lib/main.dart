import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:livekit_client/livekit_client.dart';
import 'services/rag_api.dart';
import 'services/web_bridge.dart';
import 'widgets/aria_avatar.dart';
import 'widgets/markdown_view.dart';
import 'widgets/source_cards.dart';

void main() {
  runApp(const RagTeacherApp());
}

class RagTeacherApp extends StatelessWidget {
  const RagTeacherApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Dev · LangChain RAG AI Avatar Teacher',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF070B14),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF38BDF8),
          secondary: Color(0xFFA855F7),
          surface: Color(0xFF0F172A),
        ),
        useMaterial3: true,
        inputDecorationTheme: InputDecorationTheme(
          filled: true,
          fillColor: const Color(0xE60F172A),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(11),
            borderSide: const BorderSide(color: Color(0x2894A3B8)),
          ),
          enabledBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(11),
            borderSide: const BorderSide(color: Color(0x2894A3B8)),
          ),
          focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(11),
            borderSide: const BorderSide(color: Color(0xFF38BDF8)),
          ),
          contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
        ),
      ),
      home: const RagStudioScreen(),
    );
  }
}

class ChatMessage {
  final bool isUser;
  final String text;
  final String meta;
  final List<SourceChunk> sources;

  const ChatMessage({
    required this.isUser,
    required this.text,
    this.meta = '',
    this.sources = const [],
  });
}

class RagStudioScreen extends StatefulWidget {
  const RagStudioScreen({super.key});

  @override
  State<RagStudioScreen> createState() => _RagStudioScreenState();
}

class _RagStudioScreenState extends State<RagStudioScreen> {
  final RagApiClient _api = RagApiClient();
  final TextEditingController _questionCtrl = TextEditingController();
  final TextEditingController _vectorQueryCtrl = TextEditingController();
  final TextEditingController _customUrlsCtrl = TextEditingController();
  final ScrollController _chatScrollCtrl = ScrollController();

  int _activeTab = 0;

  // Avatar & speech state
  AvatarMood _mood = AvatarMood.idle;
  String _moodLabel = 'Ready to Teach';
  int _viseme = 0;
  Timer? _lipTimer;
  bool _autoVoice = true;
  double _speechRate = 1.0;
  List<VoiceOption> _voices = [];
  String _selectedVoice = '';
  String _lastSpeechText =
      "Hi! I'm Dev. Ask me anything about Retrieval-Augmented Generation, or pick a lesson from the RAG Course to get started!";
  bool _isListeningMic = false;

  // Pipeline state
  int _pipelineStep = -1;
  String _pipelineTiming = 'Idle';

  // KB & Curriculum state
  int _totalPages = 0;
  int _totalChunks = 0;
  List<ScrapedPageInfo> _pages = [];
  List<CurriculumLesson> _curriculum = [];
  Set<String> _completedLessons = {};
  bool _geminiEnv = false;
  bool _openaiEnv = false;

  // Chat state
  final List<ChatMessage> _messages = [
    const ChatMessage(
      isUser: false,
      meta: 'Dev · RAG Teacher',
      text:
          'Welcome! I have indexed official **LangChain documentation** into ChromaDB to teach you how Retrieval-Augmented Generation works—from chunking and embeddings to retrieval optimization and Agentic RAG.\n\nTry asking a question below, use the **Mic** button to talk to me, or jump into the **RAG Course** tab!',
    ),
  ];
  List<String> _followups = [
    'What is RAG and why does retrieval matter in LangChain?',
    'How does RecursiveCharacterTextSplitter work?',
    'How can I improve retrieval quality with MMR or reranking?',
    'How does Agentic RAG work with LangGraph?',
  ];
  bool _isAsking = false;

  // Lesson state
  String? _activeLessonId;
  bool _isLoadingLesson = false;
  RagAnswer? _activeLessonAnswer;

  // Quiz state
  int _quizIndex = 0;
  QuizItem? _currentQuiz;
  int? _selectedQuizOption;
  QuizGradeResult? _quizGrade;
  bool _isGradingQuiz = false;

  // Scraper state
  bool _isScraping = false;
  double _scrapeProgress = 0.0;
  String _scrapeLabel = 'Idle';
  String _scrapeCounts = '';
  bool _crawlLinks = false;
  Timer? _scrapePollTimer;
  List<SourceChunk> _vectorSearchResults = [];
  bool _isSearchingVectors = false;

  // LLM Settings
  Map<String, dynamic> _settings = {};

  // LiveKit Photorealistic Video Avatar state
  Room? _lkRoom;
  EventsListener<RoomEvent>? _lkListener;
  VideoTrack? _lkVideoTrack;
  bool _lkConnecting = false;
  bool _lkConnected = false;
  bool _lkMicEnabled = true;
  LiveKitStatus? _lkStatus;
  String? _lkRoomName;
  String? _lkTavusConversationId;
  String _lkTavusVoiceSource = 'realtime';
  List<SourceChunk> _pendingLiveKitSources = [];
  String _lkRoomDetail = '';

  void _syncLiveKitTracks() {
    final room = _lkRoom;
    if (room == null || !mounted) return;
    VideoTrack? foundVideo;
    final names = <String>[];
    for (final p in room.remoteParticipants.values) {
      names.add(p.identity);
      for (final pub in p.videoTrackPublications) {
        if (pub.track is VideoTrack) {
          foundVideo = pub.track as VideoTrack;
        }
      }
    }
    final detail = names.isEmpty
        ? 'Room open (${room.remoteParticipants.length} remote)'
        : '${names.join(', ')}';
    if (foundVideo != _lkVideoTrack || detail != _lkRoomDetail) {
      setState(() {
        _lkVideoTrack = foundVideo;
        _lkRoomDetail = detail;
        if (foundVideo != null) {
          _mood = AvatarMood.speaking;
          _moodLabel = 'LiveKit Video Active';
        }
      });
    }
  }

  @override
  void initState() {
    super.initState();
    _loadSavedPrefs();
    _initVoices();
    _refreshStatus();
    _loadQuiz(0);
  }

  @override
  void dispose() {
    _disconnectLiveKit();
    _lipTimer?.cancel();
    _scrapePollTimer?.cancel();
    _questionCtrl.dispose();
    _vectorQueryCtrl.dispose();
    _customUrlsCtrl.dispose();
    _chatScrollCtrl.dispose();
    super.dispose();
  }

  void _loadSavedPrefs() {
    final savedSettings = WebBridge.getStorage('rag_tutor_settings');
    if (savedSettings.isNotEmpty) {
      try {
        _settings = jsonDecode(savedSettings) as Map<String, dynamic>;
      } catch (_) {}
    }
    final savedDone = WebBridge.getStorage('rag_completed_lessons');
    if (savedDone.isNotEmpty) {
      try {
        _completedLessons =
            (jsonDecode(savedDone) as List<dynamic>).map((e) => e.toString()).toSet();
      } catch (_) {}
    }
  }

  void _initVoices() {
    _refreshVoices();
    WebBridge.subscribeVoices(_refreshVoices);
  }

  void _refreshVoices() {
    final list = WebBridge.getVoices();
    if (!mounted || list.isEmpty) return;
    setState(() {
      _voices = list;
      if (_selectedVoice.isEmpty || !list.any((v) => v.name == _selectedVoice)) {
        final preferred = list.firstWhere(
          (v) => RegExp(
            r'david|mark|guy|andrew|daniel|ryan|george|steffan|brian|male|google uk english male',
            caseSensitive: false,
          ).hasMatch(v.name),
          orElse: () => list.first,
        );
        _selectedVoice = preferred.name;
      }
    });
  }

  void _startLipCadence() {
    _lipTimer?.cancel();
    const seq = [1, 2, 3, 4, 1, 2];
    int step = 0;
    _lipTimer = Timer.periodic(const Duration(milliseconds: 125), (_) {
      if (!mounted || _mood != AvatarMood.speaking) return;
      setState(() {
        _viseme = seq[step % seq.length];
      });
      step++;
    });
  }

  void _stopSpeaking() {
    WebBridge.stopSpeak();
    _lipTimer?.cancel();
    setState(() {
      _mood = AvatarMood.idle;
      _moodLabel = 'Ready to Teach';
      _viseme = 0;
    });
  }

  void _speak(String text) {
    if (text.trim().isEmpty) return;
    setState(() => _lastSpeechText = text);
    WebBridge.speak(
      text: text,
      voiceName: _selectedVoice,
      rate: _speechRate,
      onStart: () {
        if (!mounted) return;
        setState(() {
          _mood = AvatarMood.speaking;
          _moodLabel = 'Speaking';
        });
        _startLipCadence();
      },
      onViseme: (v) {
        if (!mounted || _mood != AvatarMood.speaking) return;
        setState(() => _viseme = v);
      },
      onEnd: () {
        _lipTimer?.cancel();
        if (!mounted) return;
        setState(() {
          _mood = AvatarMood.idle;
          _moodLabel = 'Ready to Teach';
          _viseme = 0;
        });
      },
    );
  }

  Future<void> _refreshStatus() async {
    try {
      final st = await _api.fetchStatus();
      final lk = await _api.fetchLiveKitStatus();
      if (!mounted) return;
      setState(() {
        _totalPages = st.totalPages;
        _totalChunks = st.totalChunks;
        _pages = st.pages;
        _curriculum = st.curriculum;
        _geminiEnv = st.geminiEnv;
        _openaiEnv = st.openaiEnv;
        _lkStatus = lk;
      });
    } catch (_) {}
  }

  Future<void> _connectLiveKit() async {
    if (_lkConnecting || _lkConnected) return;
    _stopSpeaking();

    setState(() {
      _lkConnecting = true;
      _mood = AvatarMood.searching;
      _moodLabel = 'Joining LiveKit...';
    });

    try {
      final lkInfo = await _api.fetchLiveKitStatus();
      if (!lkInfo.configured) {
        if (!mounted) return;
        setState(() {
          _lkConnecting = false;
          _lkStatus = lkInfo;
          _mood = AvatarMood.idle;
          _moodLabel = 'Ready to Teach';
        });
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('LiveKit setup incomplete — missing: ${lkInfo.missing.join(', ')}'),
            duration: const Duration(seconds: 4),
          ),
        );
        _openSettingsDialog(highlightLiveKit: true);
        return;
      }

      final tok = await _api.fetchLiveKitToken();
      final room = Room();
      final listener = room.createListener();
      room.addListener(_syncLiveKitTracks);

      listener.on<ParticipantConnectedEvent>((_) {
        _syncLiveKitTracks();
      });

      listener.on<TrackPublishedEvent>((_) {
        _syncLiveKitTracks();
      });

      listener.on<TrackSubscribedEvent>((ev) async {
        if (!mounted) return;
        if (ev.track is VideoTrack) {
          setState(() {
            _lkVideoTrack = ev.track as VideoTrack;
            _mood = AvatarMood.speaking;
            _moodLabel = 'LiveKit Video Active';
          });
          _syncLiveKitTracks();
        } else if (ev.track is AudioTrack) {
          try {
            await room.startAudio();
          } catch (_) {}
        }
      });

      listener.on<TrackUnsubscribedEvent>((ev) {
        if (!mounted) return;
        if (ev.track == _lkVideoTrack) {
          setState(() => _lkVideoTrack = null);
        }
      });

      listener.on<DataReceivedEvent>((ev) {
        if (!mounted) return;
        try {
          final decoded = jsonDecode(utf8.decode(ev.data)) as Map<String, dynamic>;
          if (decoded['type'] == 'rag_sources') {
            final srcList = ((decoded['sources'] ?? const []) as List<dynamic>)
                .map((e) => SourceChunk.fromJson(e as Map<String, dynamic>))
                .toList();
            setState(() {
              _pendingLiveKitSources = srcList;
              _pipelineStep = 5;
              _pipelineTiming = 'LiveKit RAG · ${srcList.length} chunks';
            });
          } else if (decoded['type'] == 'agent_transcript') {
            final role = (decoded['role'] ?? 'assistant').toString();
            final text = (decoded['text'] ?? '').toString().trim();
            if (text.isEmpty) return;
            setState(() {
              if (role == 'user') {
                _messages.add(ChatMessage(isUser: true, text: text, meta: 'You (Voice)'));
              } else {
                _messages.add(ChatMessage(
                  isUser: false,
                  meta: 'LiveKit Tutor · Grounded Answer',
                  text: text,
                  sources: _pendingLiveKitSources,
                ));
                _pendingLiveKitSources = [];
                _lastSpeechText = text;
              }
            });
            _scrollChatToBottom();
          }
        } catch (_) {}
      });

      listener.on<RoomDisconnectedEvent>((_) {
        if (!mounted) return;
        _cleanupLiveKitState();
      });

      await room.connect(tok.url, tok.token);
      try {
        await room.startAudio();
      } catch (_) {}
      try {
        await room.localParticipant?.setMicrophoneEnabled(true);
      } catch (micErr) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text('Microphone permission warning: $micErr')),
          );
        }
      }

      // Check if an avatar video track is already published
      VideoTrack? existingTrack;
      for (final p in room.remoteParticipants.values) {
        for (final pub in p.videoTrackPublications) {
          if (pub.track is VideoTrack) {
            existingTrack = pub.track as VideoTrack;
            break;
          }
        }
      }

      if (!mounted) {
        await room.disconnect();
        return;
      }

      setState(() {
        _lkRoom = room;
        _lkListener = listener;
        _lkVideoTrack = existingTrack;
        _lkConnecting = false;
        _lkConnected = true;
        _lkMicEnabled = true;
        _lkRoomName = tok.room;
        _lkTavusConversationId = tok.conversationId;
        _lkTavusVoiceSource = tok.tavusVoiceSource;
        _mood = existingTrack != null ? AvatarMood.speaking : AvatarMood.idle;
        _moodLabel = existingTrack != null ? 'LiveKit Video Active' : 'Connected · Waiting Video';
      });
      _syncLiveKitTracks();
    } catch (e) {
      if (!mounted) return;
      _cleanupLiveKitState();
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('LiveKit connection failed: $e')),
      );
    }
  }

  Future<void> _sendTavusAppMessage(Map<String, dynamic> payload) async {
    if (!_lkConnected || _lkRoom == null || _lkTavusConversationId == null) return;
    try {
      final msg = <String, dynamic>{
        'message_type': 'conversation',
        'conversation_id': _lkTavusConversationId,
        ...payload,
      };
      await _lkRoom!.localParticipant?.publishData(
        utf8.encode(jsonEncode(msg)),
        reliable: true,
        destinationIdentities: const ['tavus-avatar-agent'],
        topic: 'app_messages',
      );
    } catch (_) {}
  }

  Future<void> _deliverRagToAvatar(RagAnswer ans, {String? userQuestion}) async {
    if (_lkConnected &&
        _lkTavusConversationId != null &&
        (_lkTavusVoiceSource == 'tavus_echo' || _lkTavusVoiceSource == 'tavus_full')) {
      if (_lkTavusVoiceSource == 'tavus_echo') {
        await _sendTavusAppMessage({
          'event_type': 'conversation.echo',
          'properties': {
            'modality': 'text',
            'text': ans.speechText,
            'done': true,
          },
        });
      } else {
        final ctxText = ans.sources
            .take(4)
            .map((s) => '[${s.title} - ${s.section}]\n${s.text}')
            .join('\n\n');
        await _sendTavusAppMessage({
          'event_type': 'conversation.overwrite_llm_context',
          'properties': {
            'context':
                'You are teaching LangChain RAG. Ground your answer in these scraped docs:\n\n$ctxText',
          },
        });
        if (userQuestion != null && userQuestion.isNotEmpty) {
          await _sendTavusAppMessage({
            'event_type': 'conversation.respond',
            'properties': {'text': userQuestion},
          });
        }
      }
      return;
    }

    if (_autoVoice) {
      _speak(ans.speechText);
    } else {
      setState(() {
        _mood = AvatarMood.idle;
        _moodLabel = 'Ready to Teach';
      });
    }
  }

  Future<void> _disconnectLiveKit() async {
    final convId = _lkTavusConversationId;
    final roomName = _lkRoomName;
    try {
      _lkRoom?.removeListener(_syncLiveKitTracks);
      await _lkListener?.dispose();
      await _lkRoom?.disconnect();
    } catch (_) {}
    if (convId != null || roomName != null) {
      try {
        await _api.endTavusConversation(room: roomName, conversationId: convId);
      } catch (_) {}
    }
    if (mounted) _cleanupLiveKitState();
  }

  void _cleanupLiveKitState() {
    setState(() {
      _lkRoom = null;
      _lkListener = null;
      _lkVideoTrack = null;
      _lkConnecting = false;
      _lkConnected = false;
      _lkRoomName = null;
      _lkTavusConversationId = null;
      _mood = AvatarMood.idle;
      _moodLabel = 'Ready to Teach';
    });
  }

  Future<void> _toggleLiveKitMic() async {
    if (_lkRoom == null) return;
    final next = !_lkMicEnabled;
    try {
      await _lkRoom!.localParticipant?.setMicrophoneEnabled(next);
      if (mounted) setState(() => _lkMicEnabled = next);
    } catch (_) {}
  }

  String get _providerBadgeLabel {
    final p = (_settings['provider'] ?? 'auto').toString();
    if (p == 'gemini' ||
        (p == 'auto' &&
            ((_settings['gemini_api_key'] ?? '').toString().isNotEmpty || _geminiEnv))) {
      return 'Mode: Gemini + RAG';
    }
    if (p == 'openai' ||
        (p == 'auto' &&
            ((_settings['openai_api_key'] ?? '').toString().isNotEmpty || _openaiEnv))) {
      return 'Mode: OpenAI + RAG';
    }
    if (p == 'ollama') {
      return 'Mode: Ollama (${_settings['ollama_model'] ?? 'llama3.2'})';
    }
    return 'Mode: Local RAG Tutor';
  }

  Future<void> _askAria(String question) async {
    final q = question.trim();
    if (q.isEmpty || _isAsking) return;
    _questionCtrl.clear();

    setState(() {
      _messages.add(ChatMessage(isUser: true, text: q, meta: 'You'));
      _isAsking = true;
      _mood = AvatarMood.searching;
      _moodLabel = 'Retrieving LangChain Docs...';
      _pipelineStep = 2;
      _pipelineTiming = 'Searching ChromaDB...';
    });
    _scrollChatToBottom();

    try {
      final history = _messages
          .where((m) => m.meta.isNotEmpty)
          .take(6)
          .map((m) => {'role': m.isUser ? 'user' : 'assistant', 'content': m.text})
          .toList();

      final ans = await _api.ask(question: q, history: history, settings: _settings);
      if (!mounted) return;

      final badge = ans.providerUsed == 'local_tutor'
          ? 'Local RAG Tutor'
          : 'LLM: ${ans.providerUsed}';
      final fullMd = ans.fallbackNote != null
          ? '*${ans.fallbackNote}*\n\n${ans.answerMarkdown}'
          : ans.answerMarkdown;

      setState(() {
        _messages.add(ChatMessage(
          isUser: false,
          meta: 'Dev · $badge',
          text: fullMd,
          sources: ans.sources,
        ));
        if (ans.followups.isNotEmpty) _followups = ans.followups;
        _pipelineStep = 5;
        _pipelineTiming =
            '${ans.stats.retrievalMs}ms search · ${ans.stats.chunksRetrieved} chunks';
        _lastSpeechText = ans.speechText;
        _isAsking = false;
      });
      _scrollChatToBottom();

      await _deliverRagToAvatar(ans, userQuestion: q);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _messages.add(ChatMessage(
          isUser: false,
          meta: 'Dev · Error',
          text: 'Sorry, I encountered an error: $e',
        ));
        _isAsking = false;
        _mood = AvatarMood.idle;
        _moodLabel = 'Ready to Teach';
      });
    }
  }

  void _scrollChatToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_chatScrollCtrl.hasClients) {
        _chatScrollCtrl.animateTo(
          _chatScrollCtrl.position.maxScrollExtent,
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _toggleMic() {
    if (_isListeningMic) {
      WebBridge.stopMic();
      setState(() {
        _isListeningMic = false;
        _mood = AvatarMood.idle;
        _moodLabel = 'Ready to Teach';
      });
      return;
    }
    _stopSpeaking();
    final started = WebBridge.startMic(
      onResult: (transcript) {
        if (!mounted) return;
        setState(() => _isListeningMic = false);
        _askAria(transcript);
      },
      onEnd: () {
        if (!mounted) return;
        setState(() {
          _isListeningMic = false;
          if (_mood != AvatarMood.speaking && !_isAsking) {
            _mood = AvatarMood.idle;
            _moodLabel = 'Ready to Teach';
          }
        });
      },
    );
    if (started) {
      setState(() {
        _isListeningMic = true;
        _mood = AvatarMood.searching;
        _moodLabel = 'Listening...';
      });
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Speech recognition is not supported in this browser.'),
        ),
      );
    }
  }

  Future<void> _startLesson(CurriculumLesson lesson) async {
    setState(() {
      _activeLessonId = lesson.id;
      _isLoadingLesson = true;
      _mood = AvatarMood.searching;
      _moodLabel = 'Preparing Lesson...';
      _pipelineStep = 2;
      _pipelineTiming = 'Searching ChromaDB...';
    });

    try {
      final ans = await _api.startLesson(lessonId: lesson.id, settings: _settings);
      if (!mounted) return;
      _completedLessons.add(lesson.id);
      WebBridge.setStorage('rag_completed_lessons', jsonEncode(_completedLessons.toList()));

      setState(() {
        _activeLessonAnswer = ans;
        _isLoadingLesson = false;
        _pipelineStep = 5;
        _pipelineTiming =
            '${ans.stats.retrievalMs}ms search · ${ans.stats.chunksRetrieved} chunks';
        _lastSpeechText = ans.speechText;
      });
      await _deliverRagToAvatar(
        ans,
        userQuestion: 'Teach me Lesson ${lesson.step}: ${lesson.title}',
      );
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isLoadingLesson = false;
        _mood = AvatarMood.idle;
        _moodLabel = 'Ready to Teach';
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Failed to load lesson: $e')),
      );
    }
  }

  Future<void> _loadQuiz(int index) async {
    setState(() {
      _quizIndex = index;
      _selectedQuizOption = null;
      _quizGrade = null;
    });
    try {
      final q = await _api.fetchQuiz(index);
      if (!mounted) return;
      setState(() => _currentQuiz = q);
    } catch (_) {}
  }

  Future<void> _submitQuizOption(int optionIdx) async {
    final quiz = _currentQuiz;
    if (quiz == null || _isGradingQuiz || _quizGrade != null) return;

    setState(() {
      _selectedQuizOption = optionIdx;
      _isGradingQuiz = true;
      _mood = AvatarMood.searching;
      _moodLabel = 'Grading Answer...';
    });

    try {
      final res = await _api.gradeQuiz(
        quizId: quiz.id,
        selectedIndex: optionIdx,
        settings: _settings,
      );
      if (!mounted) return;
      setState(() {
        _quizGrade = res;
        _isGradingQuiz = false;
        _lastSpeechText = res.speechText;
      });
      if (_autoVoice) {
        _speak(res.speechText);
      } else {
        setState(() {
          _mood = AvatarMood.idle;
          _moodLabel = 'Ready to Teach';
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isGradingQuiz = false;
        _mood = AvatarMood.idle;
        _moodLabel = 'Ready to Teach';
      });
    }
  }

  Future<void> _triggerScrape({bool reset = false, List<String>? urls}) async {
    setState(() {
      _isScraping = true;
      _scrapeProgress = 0.08;
      _scrapeLabel = 'Starting LangChain website scrape...';
      _scrapeCounts = '';
    });

    try {
      await _api.triggerScrape(
        urls: urls,
        reset: reset,
        crawlLinks: _crawlLinks,
      );
      _scrapePollTimer?.cancel();
      _scrapePollTimer = Timer.periodic(const Duration(milliseconds: 800), (t) async {
        try {
          final st = await _api.fetchScrapeStatus();
          if (!mounted) return;
          final running = (st['running'] ?? false) as bool;
          final cur = (st['current'] ?? 0) as int;
          final tot = ((st['total'] ?? 1) as int).clamp(1, 999);
          setState(() {
            _scrapeProgress = running ? (cur / tot).clamp(0.08, 0.95) : 1.0;
            _scrapeCounts = '${st['pages_done'] ?? 0} pages · ${st['chunks_indexed'] ?? 0} chunks';
            _scrapeLabel = running
                ? 'Scraping: ${st['current_url'] ?? '...'}'
                : st['error'] != null
                    ? 'Error: ${st['error']}'
                    : 'Scrape complete! ChromaDB updated.';
          });
          if (!running) {
            t.cancel();
            setState(() => _isScraping = false);
            await _refreshStatus();
          }
        } catch (_) {}
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isScraping = false;
        _scrapeLabel = 'Error starting scrape: $e';
      });
    }
  }

  Future<void> _runVectorSearch() async {
    final q = _vectorQueryCtrl.text.trim();
    if (q.isEmpty) return;
    setState(() => _isSearchingVectors = true);
    try {
      final res = await _api.searchChunks(q);
      if (!mounted) return;
      setState(() {
        _vectorSearchResults = res;
        _isSearchingVectors = false;
      });
    } catch (_) {
      if (!mounted) return;
      setState(() => _isSearchingVectors = false);
    }
  }

  void _openSettingsDialog({bool highlightLiveKit = false}) {
    String provider = (_settings['provider'] ?? 'auto').toString();
    final geminiKey = TextEditingController(text: (_settings['gemini_api_key'] ?? '').toString());
    final rawGeminiModel = (_settings['gemini_model'] ?? '').toString().trim();
    final geminiModel = TextEditingController(
      text: (rawGeminiModel.isEmpty || rawGeminiModel == 'gemini-2.5-flash')
          ? 'gemini-3.5-flash'
          : rawGeminiModel,
    );
    final openaiKey = TextEditingController(text: (_settings['openai_api_key'] ?? '').toString());
    final openaiBase = TextEditingController(
      text: (_settings['openai_base_url'] ?? 'https://api.openai.com/v1').toString(),
    );
    final openaiModel = TextEditingController(
      text: (_settings['openai_model'] ?? 'gpt-4o-mini').toString(),
    );
    final ollamaUrl = TextEditingController(
      text: (_settings['ollama_base_url'] ?? 'http://localhost:11434').toString(),
    );
    final ollamaModel = TextEditingController(
      text: (_settings['ollama_model'] ?? 'llama3.2').toString(),
    );

    // LiveKit Photorealistic Avatar controllers
    final saved = _lkStatus?.savedFields ?? const {};
    String lkAvatarProvider = _lkStatus?.avatarProvider ?? 'tavus';
    const voiceSources = ['realtime', 'tavus_echo', 'tavus_full'];
    String lkTavusVoiceSource = voiceSources.contains(_lkStatus?.tavusVoiceSource)
        ? _lkStatus!.tavusVoiceSource
        : 'realtime';
    const geminiVoices = ['Charon', 'Fenrir', 'Puck', 'Orus', 'Aoede', 'Kore'];
    String lkGeminiVoice = geminiVoices.contains(_lkStatus?.geminiVoice)
        ? _lkStatus!.geminiVoice
        : 'Charon';
    final lkUrl = TextEditingController(text: _lkStatus?.livekitUrl ?? '');
    final lkApiKey = TextEditingController();
    final lkApiSecret = TextEditingController();
    final tavusKey = TextEditingController();
    final tavusReplica = TextEditingController(text: _lkStatus?.tavusReplicaId ?? '');
    final tavusPersona = TextEditingController(text: _lkStatus?.tavusPersonaId ?? '');
    final simliKey = TextEditingController();
    final simliFace = TextEditingController(text: _lkStatus?.simliFaceId ?? '');
    final beyKey = TextEditingController();
    final beyAvatar = TextEditingController(text: _lkStatus?.beyAvatarId ?? '');
    String? dialogError;
    bool saving = false;

    String hintForSecret(String key, String label) =>
        saved[key] == true ? '$label (Saved — leave blank to keep)' : label;

    showDialog(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDlgState) => AlertDialog(
          backgroundColor: const Color(0xFF0F172A),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: const BorderSide(color: Color(0x3394A3B8)),
          ),
          title: Text(
            highlightLiveKit
                ? 'Configure LiveKit Photorealistic Avatar'
                : 'AI Tutor & LiveKit Avatar Settings',
          ),
          content: SizedBox(
            width: 520,
            child: SingleChildScrollView(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: const Color(0x220284C7),
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(
                        color: highlightLiveKit
                            ? const Color(0xFF38BDF8)
                            : const Color(0x4438BDF8),
                      ),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text(
                          'LiveKit Photorealistic Video Avatar',
                          style: TextStyle(
                            fontSize: 13.5,
                            fontWeight: FontWeight.w700,
                            color: Color(0xFF7DD3FC),
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          _lkStatus?.configured == true
                              ? 'Configured (${_lkStatus!.avatarProvider}). Ready to stream live WebRTC video.'
                              : 'Missing: ${(_lkStatus?.missing ?? ['LIVEKIT_URL', 'LIVEKIT_API_KEY', 'LIVEKIT_API_SECRET']).join(', ')}',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: _lkStatus?.configured == true
                                ? const Color(0xFF86EFAC)
                                : const Color(0xFFFDE68A),
                          ),
                        ),
                        if (dialogError != null) ...[
                          const SizedBox(height: 6),
                          Text(
                            dialogError!,
                            style: const TextStyle(
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              color: Color(0xFFFCA5A5),
                            ),
                          ),
                        ],
                        const SizedBox(height: 10),
                        TextField(
                          controller: lkUrl,
                          decoration: const InputDecoration(
                            labelText: 'LiveKit URL (e.g. wss://your-project.livekit.cloud)',
                          ),
                        ),
                        const SizedBox(height: 8),
                        Row(
                          children: [
                            Expanded(
                              child: TextField(
                                controller: lkApiKey,
                                obscureText: true,
                                decoration: InputDecoration(
                                  labelText: hintForSecret('LIVEKIT_API_KEY', 'LiveKit API Key'),
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: TextField(
                                controller: lkApiSecret,
                                obscureText: true,
                                decoration: InputDecoration(
                                  labelText: hintForSecret('LIVEKIT_API_SECRET', 'LiveKit API Secret'),
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        DropdownButtonFormField<String>(
                          initialValue: lkAvatarProvider,
                          decoration: const InputDecoration(labelText: 'Photorealistic Avatar Provider'),
                          items: const [
                            DropdownMenuItem(value: 'tavus', child: Text('Tavus (Conversational Video Replica)')),
                            DropdownMenuItem(value: 'simli', child: Text('Simli (Low-Latency Real-Time Face)')),
                            DropdownMenuItem(value: 'bey', child: Text('Beyond Presence (Bey Digital Human)')),
                          ],
                          onChanged: (v) => setDlgState(() => lkAvatarProvider = v ?? 'tavus'),
                        ),
                        const SizedBox(height: 8),
                        if (lkAvatarProvider == 'tavus') ...[
                          TextField(
                            controller: tavusKey,
                            obscureText: true,
                            decoration: InputDecoration(
                              labelText: hintForSecret('TAVUS_API_KEY', 'Tavus API Key'),
                            ),
                          ),
                          const SizedBox(height: 8),
                          Row(
                            children: [
                              Expanded(
                                child: TextField(
                                  controller: tavusReplica,
                                  decoration: const InputDecoration(labelText: 'Tavus Replica ID'),
                                ),
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: TextField(
                                  controller: tavusPersona,
                                  decoration: const InputDecoration(labelText: 'Tavus Persona ID'),
                                ),
                              ),
                            ],
                          ),
                        ] else if (lkAvatarProvider == 'simli') ...[
                          Row(
                            children: [
                              Expanded(
                                child: TextField(
                                  controller: simliKey,
                                  obscureText: true,
                                  decoration: InputDecoration(
                                    labelText: hintForSecret('SIMLI_API_KEY', 'Simli API Key'),
                                  ),
                                ),
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: TextField(
                                  controller: simliFace,
                                  decoration: const InputDecoration(labelText: 'Simli Face ID'),
                                ),
                              ),
                            ],
                          ),
                        ] else ...[
                          Row(
                            children: [
                              Expanded(
                                child: TextField(
                                  controller: beyKey,
                                  obscureText: true,
                                  decoration: InputDecoration(
                                    labelText: hintForSecret('BEY_API_KEY', 'Beyond Presence API Key'),
                                  ),
                                ),
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: TextField(
                                  controller: beyAvatar,
                                  decoration: const InputDecoration(labelText: 'Avatar ID (optional)'),
                                ),
                              ),
                            ],
                          ),
                        ],
                        const SizedBox(height: 10),
                        if (lkAvatarProvider == 'tavus') ...[
                          DropdownButtonFormField<String>(
                            initialValue: lkTavusVoiceSource,
                            decoration: const InputDecoration(labelText: 'Tavus Voice Source'),
                            items: const [
                              DropdownMenuItem(
                                value: 'realtime',
                                child: Text('LiveKit Gemini Voice (Male Charon) + Tavus Video'),
                              ),
                              DropdownMenuItem(
                                value: 'tavus_echo',
                                child: Text('Tavus Replica Voice (Echo Text Mode — RAG grounded)'),
                              ),
                              DropdownMenuItem(
                                value: 'tavus_full',
                                child: Text('Tavus Full CVI Voice (Tavus Persona LLM + Voice)'),
                              ),
                            ],
                            onChanged: (v) =>
                                setDlgState(() => lkTavusVoiceSource = v ?? 'realtime'),
                          ),
                          const SizedBox(height: 10),
                        ],
                        DropdownButtonFormField<String>(
                          initialValue: lkGeminiVoice,
                          decoration: const InputDecoration(labelText: 'LiveKit Avatar Voice (Gemini)'),
                          items: const [
                            DropdownMenuItem(value: 'Charon', child: Text('Charon (Male - Clear Studio)')),
                            DropdownMenuItem(value: 'Fenrir', child: Text('Fenrir (Male - Warm)')),
                            DropdownMenuItem(value: 'Puck', child: Text('Puck (Male - Energetic)')),
                            DropdownMenuItem(value: 'Orus', child: Text('Orus (Male - Deep)')),
                            DropdownMenuItem(value: 'Aoede', child: Text('Aoede (Female)')),
                            DropdownMenuItem(value: 'Kore', child: Text('Kore (Female)')),
                          ],
                          onChanged: (v) => setDlgState(() => lkGeminiVoice = v ?? 'Charon'),
                        ),
                        const SizedBox(height: 10),
                        const Text(
                          'Realtime Voice + LLM Key (required for LiveKit Agent speech):',
                          style: TextStyle(fontSize: 11.5, fontWeight: FontWeight.w600, color: Color(0xFFBAE6FD)),
                        ),
                        const SizedBox(height: 6),
                        Row(
                          children: [
                            Expanded(
                              child: TextField(
                                controller: geminiKey,
                                obscureText: true,
                                decoration: InputDecoration(
                                  labelText: hintForSecret('GEMINI_API_KEY', 'Gemini API Key'),
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: TextField(
                                controller: openaiKey,
                                obscureText: true,
                                decoration: InputDecoration(
                                  labelText: hintForSecret('OPENAI_API_KEY', 'Or OpenAI API Key'),
                                ),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 14),
                  const Text(
                    'Text & Fallback Mode Settings',
                    style: TextStyle(fontSize: 13.5, fontWeight: FontWeight.w700),
                  ),
                  const SizedBox(height: 4),
                  const Text(
                    'Text mode works out-of-the-box with zero keys via Local RAG Tutor.',
                    style: TextStyle(fontSize: 12, color: Color(0xFF94A3B8)),
                  ),
                  const SizedBox(height: 10),
                  DropdownButtonFormField<String>(
                    initialValue: provider,
                    decoration: const InputDecoration(labelText: 'Text Mode Provider'),
                    items: const [
                      DropdownMenuItem(value: 'auto', child: Text('Auto (Use key if set, else Local Tutor)')),
                      DropdownMenuItem(value: 'local_tutor', child: Text('Built-in Local RAG Tutor (Zero Key)')),
                      DropdownMenuItem(value: 'gemini', child: Text('Google Gemini')),
                      DropdownMenuItem(value: 'openai', child: Text('OpenAI / Compatible API')),
                      DropdownMenuItem(value: 'ollama', child: Text('Ollama (Local Server)')),
                    ],
                    onChanged: (v) => setDlgState(() => provider = v ?? 'auto'),
                  ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: geminiModel,
                    decoration: const InputDecoration(labelText: 'Gemini Model'),
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: openaiBase,
                          decoration: const InputDecoration(labelText: 'OpenAI Base URL'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: TextField(
                          controller: openaiModel,
                          decoration: const InputDecoration(labelText: 'OpenAI Model'),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Expanded(
                        child: TextField(
                          controller: ollamaUrl,
                          decoration: const InputDecoration(labelText: 'Ollama URL'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: TextField(
                          controller: ollamaModel,
                          decoration: const InputDecoration(labelText: 'Ollama Model'),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          actions: [
            TextButton(
              onPressed: saving ? null : () => Navigator.pop(ctx),
              child: const Text('Cancel'),
            ),
            FilledButton(
              onPressed: saving
                  ? null
                  : () async {
                      setDlgState(() {
                        saving = true;
                        dialogError = null;
                      });
                      setState(() {
                        _settings = {
                          'provider': provider,
                          'gemini_api_key': geminiKey.text.trim(),
                          'gemini_model': geminiModel.text.trim(),
                          'openai_api_key': openaiKey.text.trim(),
                          'openai_base_url': openaiBase.text.trim(),
                          'openai_model': openaiModel.text.trim(),
                          'ollama_base_url': ollamaUrl.text.trim(),
                          'ollama_model': ollamaModel.text.trim(),
                        };
                      });
                      WebBridge.setStorage('rag_tutor_settings', jsonEncode(_settings));

                      final lkPayload = <String, String>{
                        'AVATAR_PROVIDER': lkAvatarProvider,
                        'TAVUS_VOICE_SOURCE': lkTavusVoiceSource,
                        'GEMINI_REALTIME_VOICE': lkGeminiVoice,
                        if (lkUrl.text.trim().isNotEmpty) 'LIVEKIT_URL': lkUrl.text.trim(),
                        if (lkApiKey.text.trim().isNotEmpty) 'LIVEKIT_API_KEY': lkApiKey.text.trim(),
                        if (lkApiSecret.text.trim().isNotEmpty) 'LIVEKIT_API_SECRET': lkApiSecret.text.trim(),
                        if (tavusKey.text.trim().isNotEmpty) 'TAVUS_API_KEY': tavusKey.text.trim(),
                        if (tavusReplica.text.trim().isNotEmpty) 'TAVUS_REPLICA_ID': tavusReplica.text.trim(),
                        if (tavusPersona.text.trim().isNotEmpty) 'TAVUS_PERSONA_ID': tavusPersona.text.trim(),
                        if (simliKey.text.trim().isNotEmpty) 'SIMLI_API_KEY': simliKey.text.trim(),
                        if (simliFace.text.trim().isNotEmpty) 'SIMLI_FACE_ID': simliFace.text.trim(),
                        if (beyKey.text.trim().isNotEmpty) 'BEY_API_KEY': beyKey.text.trim(),
                        if (beyAvatar.text.trim().isNotEmpty) 'BEY_AVATAR_ID': beyAvatar.text.trim(),
                        if (geminiKey.text.trim().isNotEmpty) 'GEMINI_API_KEY': geminiKey.text.trim(),
                        if (openaiKey.text.trim().isNotEmpty) 'OPENAI_API_KEY': openaiKey.text.trim(),
                      };

                      LiveKitStatus? updated;
                      try {
                        updated = await _api.saveLiveKitConfig(lkPayload);
                        if (mounted) setState(() => _lkStatus = updated);
                      } catch (e) {
                        setDlgState(() {
                          saving = false;
                          dialogError = 'Failed to save config: $e';
                        });
                        return;
                      }

                      if (highlightLiveKit && !(updated.configured)) {
                        setDlgState(() {
                          saving = false;
                          dialogError =
                              'Still missing: ${updated!.missing.join(', ')}. Please fill that field to connect.';
                        });
                        return;
                      }

                      if (ctx.mounted) Navigator.pop(ctx);
                      if (highlightLiveKit && updated.configured) {
                        _connectLiveKit();
                      }
                    },
              child: Text(
                saving
                    ? 'Saving...'
                    : (highlightLiveKit ? 'Save & Connect LiveKit' : 'Save Settings'),
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Container(
        decoration: const BoxDecoration(
          gradient: RadialGradient(
            center: Alignment(-0.8, -0.8),
            radius: 1.3,
            colors: [Color(0x2238BDF8), Color(0xFF070B14)],
          ),
        ),
        child: SafeArea(
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 1460),
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: [
                    _buildTopBar(),
                    const SizedBox(height: 14),
                    Expanded(
                      child: LayoutBuilder(
                        builder: (context, constraints) {
                          if (constraints.maxWidth >= 980) {
                            return Row(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                SizedBox(
                                  width: 375,
                                  child: SingleChildScrollView(child: _buildAvatarPanel()),
                                ),
                                const SizedBox(width: 16),
                                Expanded(child: _buildWorkspacePanel()),
                              ],
                            );
                          }
                          return SingleChildScrollView(
                            child: Column(
                              children: [
                                _buildAvatarPanel(),
                                const SizedBox(height: 14),
                                SizedBox(height: 640, child: _buildWorkspacePanel()),
                              ],
                            ),
                          );
                        },
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
      decoration: BoxDecoration(
        color: const Color(0xD90F172A),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0x2894A3B8)),
      ),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 12,
        runSpacing: 10,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 40,
                height: 40,
                decoration: BoxDecoration(
                  color: const Color(0x1A38BDF8),
                  borderRadius: BorderRadius.circular(11),
                  border: Border.all(color: const Color(0x4438BDF8)),
                ),
                child: const Icon(Icons.auto_awesome, color: Color(0xFF38BDF8), size: 22),
              ),
              const SizedBox(width: 12),
              const Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'LangChain RAG Teacher',
                    style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
                  ),
                  Text(
                    'Flutter UI · Scraped from docs.langchain.com · Taught by Dev AI Avatar',
                    style: TextStyle(fontSize: 12, color: Color(0xFF94A3B8)),
                  ),
                ],
              ),
            ],
          ),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
                decoration: BoxDecoration(
                  color: const Color(0x1A22C55E),
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(color: const Color(0x4422C55E)),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 7,
                      height: 7,
                      decoration: const BoxDecoration(
                        shape: BoxShape.circle,
                        color: Color(0xFF22C55E),
                      ),
                    ),
                    const SizedBox(width: 7),
                    Text(
                      '$_totalPages LangChain pages · $_totalChunks chunks',
                      style: const TextStyle(fontSize: 12, color: Color(0xFFBBF7D0)),
                    ),
                  ],
                ),
              ),
              OutlinedButton(
                onPressed: _openSettingsDialog,
                style: OutlinedButton.styleFrom(
                  foregroundColor: const Color(0xFFF1F5F9),
                  side: const BorderSide(color: Color(0x2894A3B8)),
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
                child: Text(_providerBadgeLabel, style: const TextStyle(fontSize: 12)),
              ),
              ElevatedButton.icon(
                onPressed: () {
                  setState(() => _activeTab = 3);
                  _triggerScrape();
                },
                icon: const Icon(Icons.cloud_download_outlined, size: 16),
                label: const Text('Scrape LangChain Docs', style: TextStyle(fontSize: 12.5)),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF0284C7),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildAvatarPanel() {
    Color badgeBg = const Color(0x2494A3B8);
    Color badgeBorder = const Color(0x3394A3B8);
    Color badgeFg = const Color(0xFFCBD5E1);
    if (_mood == AvatarMood.searching) {
      badgeBg = const Color(0x29F59E0B);
      badgeBorder = const Color(0x77F59E0B);
      badgeFg = const Color(0xFFFDE68A);
    } else if (_mood == AvatarMood.speaking) {
      badgeBg = const Color(0x2E38BDF8);
      badgeBorder = const Color(0x8838BDF8);
      badgeFg = const Color(0xFFBAE6FD);
    }

    return Container(
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: const Color(0xD90F172A),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0x2894A3B8)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Dev', style: TextStyle(fontSize: 17, fontWeight: FontWeight.w700)),
                  Text(
                    'RAG Architecture Tutor',
                    style: TextStyle(fontSize: 11.5, color: Color(0xFF94A3B8)),
                  ),
                ],
              ),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(
                  color: badgeBg,
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(color: badgeBorder),
                ),
                child: Text(
                  _moodLabel,
                  style: TextStyle(fontSize: 11.5, fontWeight: FontWeight.w600, color: badgeFg),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          AriaAvatarWidget(
            mood: _mood,
            viseme: _viseme,
            livekitVideoTrack: _lkVideoTrack,
            livekitConnected: _lkConnected,
            livekitConnecting: _lkConnecting,
            avatarProvider: _lkStatus?.avatarProvider ?? 'tavus',
            roomStatusDetail: _lkRoomDetail,
          ),
          const SizedBox(height: 10),
          // LiveKit Real-Time Video Avatar Call Controls
          Row(
            children: [
              Expanded(
                child: ElevatedButton.icon(
                  onPressed: _lkConnecting
                      ? null
                      : (_lkConnected ? _disconnectLiveKit : _connectLiveKit),
                  icon: Icon(
                    _lkConnected
                        ? Icons.call_end_rounded
                        : Icons.videocam_rounded,
                    size: 16,
                  ),
                  label: Text(
                    _lkConnecting
                        ? 'Connecting LiveKit...'
                        : _lkConnected
                            ? 'End LiveKit Video'
                            : (_lkStatus?.configured == true
                                ? 'Start LiveKit Video'
                                : 'Connect LiveKit Video'),
                    style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                  ),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _lkConnected
                        ? const Color(0xFFB91C1C)
                        : const Color(0xFF7C3AED),
                    foregroundColor: Colors.white,
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                ),
              ),
              if (_lkConnected) ...[
                const SizedBox(width: 6),
                IconButton(
                  onPressed: _toggleLiveKitMic,
                  tooltip: _lkMicEnabled ? 'Mute LiveKit Mic' : 'Unmute LiveKit Mic',
                  style: IconButton.styleFrom(
                    backgroundColor: _lkMicEnabled
                        ? const Color(0x2822C55E)
                        : const Color(0x28EF4444),
                    side: BorderSide(
                      color: _lkMicEnabled
                          ? const Color(0xFF22C55E)
                          : const Color(0xFFEF4444),
                    ),
                  ),
                  icon: Icon(
                    _lkMicEnabled ? Icons.mic : Icons.mic_off,
                    size: 18,
                    color: Colors.white,
                  ),
                ),
              ] else ...[
                const SizedBox(width: 6),
                IconButton(
                  onPressed: () => _openSettingsDialog(highlightLiveKit: true),
                  tooltip: 'LiveKit Avatar Settings',
                  style: IconButton.styleFrom(
                    backgroundColor: const Color(0xB81E293B),
                    side: const BorderSide(color: Color(0x2894A3B8)),
                  ),
                  icon: const Icon(Icons.tune_rounded, size: 18, color: Colors.white),
                ),
              ],
            ],
          ),
          const SizedBox(height: 10),
          // Voice buttons
          Row(
            children: [
              ElevatedButton.icon(
                onPressed: () {
                  if (_mood == AvatarMood.speaking) {
                    _stopSpeaking();
                  } else {
                    _speak(_lastSpeechText);
                  }
                },
                icon: Icon(
                  _mood == AvatarMood.speaking ? Icons.pause_rounded : Icons.volume_up_rounded,
                  size: 16,
                ),
                label: Text(
                  _mood == AvatarMood.speaking ? 'Mute' : 'Speak Last',
                  style: const TextStyle(fontSize: 12),
                ),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF0284C7),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 8),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(9)),
                ),
              ),
              const SizedBox(width: 6),
              OutlinedButton(
                onPressed: _stopSpeaking,
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  side: const BorderSide(color: Color(0x2894A3B8)),
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(9)),
                ),
                child: const Text('Stop', style: TextStyle(fontSize: 12)),
              ),
              const Spacer(),
              const Text('Auto-Voice', style: TextStyle(fontSize: 11.5, color: Color(0xFF94A3B8))),
              Transform.scale(
                scale: 0.78,
                child: Switch(
                  value: _autoVoice,
                  onChanged: (v) => setState(() => _autoVoice = v),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: DropdownButtonFormField<String>(
                  initialValue: _voices.any((v) => v.name == _selectedVoice) ? _selectedVoice : null,
                  isExpanded: true,
                  decoration: const InputDecoration(
                    isDense: true,
                    contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                  ),
                  hint: const Text('Browser Default Voice', style: TextStyle(fontSize: 12)),
                  items: _voices
                      .map((v) => DropdownMenuItem(
                            value: v.name,
                            child: Text(
                              v.displayLabel,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(fontSize: 12),
                            ),
                          ))
                      .toList(),
                  onChanged: (v) => setState(() => _selectedVoice = v ?? ''),
                ),
              ),
              const SizedBox(width: 8),
              SizedBox(
                width: 78,
                child: DropdownButtonFormField<double>(
                  initialValue: _speechRate,
                  decoration: const InputDecoration(
                    isDense: true,
                    contentPadding: EdgeInsets.symmetric(horizontal: 8, vertical: 8),
                  ),
                  items: const [
                    DropdownMenuItem(value: 0.9, child: Text('0.9x', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: 1.0, child: Text('1.0x', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: 1.15, child: Text('1.15x', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: 1.3, child: Text('1.3x', style: TextStyle(fontSize: 12))),
                  ],
                  onChanged: (v) => setState(() => _speechRate = v ?? 1.0),
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          // Teleprompter
          Container(
            width: double.infinity,
            constraints: const BoxConstraints(maxHeight: 112),
            padding: const EdgeInsets.all(10),
            decoration: BoxDecoration(
              color: const Color(0xAA020617),
              borderRadius: BorderRadius.circular(11),
              border: Border.all(color: const Color(0x2894A3B8)),
            ),
            child: SingleChildScrollView(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'DEV LIVE SCRIPT',
                    style: TextStyle(
                      fontSize: 10,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.9,
                      color: Color(0xFF38BDF8),
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    _lastSpeechText,
                    style: const TextStyle(fontSize: 12, height: 1.45, color: Color(0xFFE2E8F0)),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 10),
          RagPipelineStepper(
            activeStep: _pipelineStep,
            timingLabel: _pipelineTiming,
          ),
        ],
      ),
    );
  }

  Widget _buildWorkspacePanel() {
    const tabs = [
      'Ask Dev (Chat & Voice)',
      'RAG Course (6 Lessons)',
      'Quiz Mode',
      'LangChain Scraper & KB',
    ];

    return Container(
      decoration: BoxDecoration(
        color: const Color(0xD90F172A),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0x2894A3B8)),
      ),
      child: Column(
        children: [
          Container(
            width: double.infinity,
            padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
            decoration: const BoxDecoration(
              border: Border(bottom: BorderSide(color: Color(0x2894A3B8))),
            ),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children: List.generate(tabs.length, (i) {
                  final active = _activeTab == i;
                  return InkWell(
                    onTap: () => setState(() => _activeTab = i),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
                      decoration: BoxDecoration(
                        border: Border(
                          bottom: BorderSide(
                            width: 2.2,
                            color: active ? const Color(0xFF38BDF8) : Colors.transparent,
                          ),
                        ),
                      ),
                      child: Text(
                        tabs[i],
                        style: TextStyle(
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                          color: active ? const Color(0xFF38BDF8) : const Color(0xFF94A3B8),
                        ),
                      ),
                    ),
                  );
                }),
              ),
            ),
          ),
          Expanded(
            child: IndexedStack(
              index: _activeTab,
              children: [
                _buildChatTab(),
                _buildCourseTab(),
                _buildQuizTab(),
                _buildScraperTab(),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildChatTab() {
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        children: [
          Expanded(
            child: ListView.separated(
              controller: _chatScrollCtrl,
              itemCount: _messages.length,
              separatorBuilder: (_, __) => const SizedBox(height: 12),
              itemBuilder: (context, idx) {
                final m = _messages[idx];
                return Align(
                  alignment: m.isUser ? Alignment.centerRight : Alignment.centerLeft,
                  child: ConstrainedBox(
                    constraints: BoxConstraints(
                      maxWidth: m.isUser ? 540 : double.infinity,
                    ),
                    child: Container(
                      padding: const EdgeInsets.all(14),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(14),
                        color: m.isUser
                            ? const Color(0x3D0284C7)
                            : const Color(0xA61E293B),
                        border: Border.all(
                          color: m.isUser
                              ? const Color(0x5538BDF8)
                              : const Color(0x2894A3B8),
                        ),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            m.meta,
                            style: const TextStyle(
                              fontSize: 11.5,
                              fontWeight: FontWeight.w700,
                              color: Color(0xFF38BDF8),
                            ),
                          ),
                          const SizedBox(height: 6),
                          if (m.isUser)
                            SelectableText(
                              m.text,
                              style: const TextStyle(fontSize: 14, color: Colors.white),
                            )
                          else
                            SimpleMarkdownView(markdown: m.text),
                          if (m.sources.isNotEmpty) SourcesGrid(sources: m.sources),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
          ),
          const SizedBox(height: 10),
          SizedBox(
            width: double.infinity,
            child: Wrap(
              spacing: 8,
              runSpacing: 6,
              children: _followups
                  .map(
                    (f) => ActionChip(
                      label: Text(f, style: const TextStyle(fontSize: 12)),
                      backgroundColor: const Color(0xCC1E293B),
                      side: const BorderSide(color: Color(0x2894A3B8)),
                      onPressed: () => _askAria(f),
                    ),
                  )
                  .toList(),
            ),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              IconButton(
                onPressed: _toggleMic,
                tooltip: 'Ask using your microphone',
                style: IconButton.styleFrom(
                  backgroundColor: _isListeningMic
                      ? const Color(0x38EF4444)
                      : const Color(0xB81E293B),
                  side: BorderSide(
                    color: _isListeningMic
                        ? const Color(0xFFEF4444)
                        : const Color(0x2894A3B8),
                  ),
                ),
                icon: Icon(
                  _isListeningMic ? Icons.mic : Icons.mic_none_rounded,
                  color: _isListeningMic ? const Color(0xFFFCA5A5) : Colors.white,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: TextField(
                  controller: _questionCtrl,
                  onSubmitted: _askAria,
                  decoration: const InputDecoration(
                    hintText: 'Ask Dev anything about RAG in LangChain...',
                  ),
                ),
              ),
              const SizedBox(width: 8),
              ElevatedButton(
                onPressed: _isAsking ? null : () => _askAria(_questionCtrl.text),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF0284C7),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 14),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(11)),
                ),
                child: Text(_isAsking ? 'Thinking...' : 'Ask Dev'),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildCourseTab() {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Structured LangChain RAG Curriculum',
            style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 4),
          const Text(
            'Click any module below. Dev retrieves the corresponding LangChain documentation from ChromaDB and teaches you step-by-step.',
            style: TextStyle(fontSize: 13, color: Color(0xFF94A3B8)),
          ),
          const SizedBox(height: 14),
          Wrap(
            spacing: 12,
            runSpacing: 12,
            children: _curriculum.map((l) {
              final active = _activeLessonId == l.id;
              final done = _completedLessons.contains(l.id);
              return InkWell(
                onTap: () => _startLesson(l),
                borderRadius: BorderRadius.circular(14),
                child: Container(
                  width: 280,
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(14),
                    color: active ? const Color(0x380E7490) : const Color(0xA61E293B),
                    border: Border.all(
                      color: active ? const Color(0xFF38BDF8) : const Color(0x2894A3B8),
                    ),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Text(
                            'MODULE ${l.step} · ${l.duration}',
                            style: const TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.w700,
                              color: Color(0xFF38BDF8),
                            ),
                          ),
                          if (done)
                            Container(
                              padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                              decoration: BoxDecoration(
                                color: const Color(0x2922C55E),
                                borderRadius: BorderRadius.circular(999),
                              ),
                              child: const Text(
                                'Completed',
                                style: TextStyle(fontSize: 10.5, color: Color(0xFF86EFAC)),
                              ),
                            ),
                        ],
                      ),
                      const SizedBox(height: 7),
                      Text(
                        l.title,
                        style: const TextStyle(fontSize: 14.5, fontWeight: FontWeight.w700),
                      ),
                      const SizedBox(height: 5),
                      Text(
                        l.subtitle,
                        style: const TextStyle(fontSize: 12, color: Color(0xFF94A3B8), height: 1.38),
                      ),
                    ],
                  ),
                ),
              );
            }).toList(),
          ),
          if (_isLoadingLesson || _activeLessonAnswer != null) ...[
            const SizedBox(height: 16),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: const Color(0xC80F172A),
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: const Color(0x7238BDF8)),
              ),
              child: _isLoadingLesson
                  ? const Row(
                      children: [
                        SizedBox(
                          width: 18,
                          height: 18,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        ),
                        SizedBox(width: 12),
                        Text('Dev is retrieving the LangChain guide...'),
                      ],
                    )
                  : Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Expanded(
                              child: Text(
                                _activeLessonAnswer?.lesson != null
                                    ? 'Module ${_activeLessonAnswer!.lesson!.step}: ${_activeLessonAnswer!.lesson!.title}'
                                    : 'Lesson',
                                style: const TextStyle(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                            ),
                            OutlinedButton(
                              onPressed: () {
                                setState(() => _activeTab = 2);
                                if (_currentQuiz != null && _autoVoice) {
                                  _speak(_currentQuiz!.speechText);
                                }
                              },
                              child: const Text('Quiz me on RAG', style: TextStyle(fontSize: 12)),
                            ),
                          ],
                        ),
                        const SizedBox(height: 10),
                        SimpleMarkdownView(markdown: _activeLessonAnswer!.answerMarkdown),
                        SourcesGrid(sources: _activeLessonAnswer!.sources),
                      ],
                    ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildQuizTab() {
    final quiz = _currentQuiz;
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'RAG Knowledge Check',
                      style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
                    ),
                    SizedBox(height: 3),
                    Text(
                      'Test your understanding—Dev grades your answer and proves it using scraped LangChain docs.',
                      style: TextStyle(fontSize: 13, color: Color(0xFF94A3B8)),
                    ),
                  ],
                ),
              ),
              OutlinedButton(
                onPressed: () => _loadQuiz(_quizIndex + 1),
                child: const Text('Next Question'),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: const Color(0x991E293B),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0x2894A3B8)),
            ),
            child: quiz == null
                ? const Center(child: CircularProgressIndicator())
                : Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'QUESTION ${quiz.index + 1} OF ${quiz.total}',
                        style: const TextStyle(
                          fontSize: 11.5,
                          fontWeight: FontWeight.w700,
                          letterSpacing: 0.9,
                          color: Color(0xFF38BDF8),
                        ),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        quiz.question,
                        style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600, height: 1.4),
                      ),
                      const SizedBox(height: 14),
                      ...List.generate(quiz.options.length, (i) {
                        Color bg = const Color(0xD90F172A);
                        Color border = const Color(0x2894A3B8);
                        if (_quizGrade != null) {
                          if (i == _quizGrade!.correctIndex) {
                            bg = const Color(0x2622C55E);
                            border = const Color(0xFF22C55E);
                          } else if (i == _selectedQuizOption && !_quizGrade!.correct) {
                            bg = const Color(0x26EF4444);
                            border = const Color(0xFFEF4444);
                          }
                        }
                        return Padding(
                          padding: const EdgeInsets.only(bottom: 9),
                          child: InkWell(
                            onTap: _quizGrade == null ? () => _submitQuizOption(i) : null,
                            borderRadius: BorderRadius.circular(11),
                            child: Container(
                              width: double.infinity,
                              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                              decoration: BoxDecoration(
                                color: bg,
                                borderRadius: BorderRadius.circular(11),
                                border: Border.all(color: border),
                              ),
                              child: Text(
                                quiz.options[i],
                                style: const TextStyle(fontSize: 13.5),
                              ),
                            ),
                          ),
                        );
                      }),
                      if (_isGradingQuiz)
                        const Padding(
                          padding: EdgeInsets.only(top: 8),
                          child: Row(
                            children: [
                              SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2)),
                              SizedBox(width: 10),
                              Text('Dev is verifying against LangChain docs...'),
                            ],
                          ),
                        ),
                      if (_quizGrade != null) ...[
                        const SizedBox(height: 10),
                        Container(
                          padding: const EdgeInsets.all(14),
                          decoration: BoxDecoration(
                            color: const Color(0xB3020617),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: const Color(0x2894A3B8)),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              SimpleMarkdownView(markdown: _quizGrade!.explanationMarkdown),
                              SourcesGrid(sources: _quizGrade!.sources),
                            ],
                          ),
                        ),
                      ],
                    ],
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildScraperTab() {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: const Color(0x801E293B),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0x2894A3B8)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Wrap(
                  alignment: WrapAlignment.spaceBetween,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  spacing: 12,
                  runSpacing: 10,
                  children: [
                    const Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'LangChain Web Scraper & ChromaDB Index',
                          style: TextStyle(fontSize: 16.5, fontWeight: FontWeight.w700),
                        ),
                        SizedBox(height: 3),
                        Text(
                          'Scrapes live RAG pages from docs.langchain.com and embeds them locally with all-MiniLM-L6-v2.',
                          style: TextStyle(fontSize: 12.5, color: Color(0xFF94A3B8)),
                        ),
                      ],
                    ),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        ElevatedButton(
                          onPressed: _isScraping ? null : () => _triggerScrape(reset: false),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF0284C7),
                            foregroundColor: Colors.white,
                          ),
                          child: const Text('Scrape & Refresh Docs'),
                        ),
                        const SizedBox(width: 8),
                        OutlinedButton(
                          onPressed: _isScraping ? null : () => _triggerScrape(reset: true),
                          child: const Text('Fresh Re-index'),
                        ),
                      ],
                    ),
                  ],
                ),
                if (_isScraping || _scrapeProgress > 0) ...[
                  const SizedBox(height: 12),
                  Container(
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: const Color(0xA6020617),
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: const Color(0x2894A3B8)),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Expanded(
                              child: Text(
                                _scrapeLabel,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(fontSize: 12),
                              ),
                            ),
                            Text(_scrapeCounts, style: const TextStyle(fontSize: 12, color: Color(0xFF38BDF8))),
                          ],
                        ),
                        const SizedBox(height: 7),
                        LinearProgressIndicator(
                          value: _scrapeProgress,
                          borderRadius: BorderRadius.circular(999),
                        ),
                      ],
                    ),
                  ),
                ],
                const SizedBox(height: 8),
                ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  title: const Text(
                    'Scrape specific LangChain URLs (optional)',
                    style: TextStyle(fontSize: 13, color: Color(0xFF38BDF8)),
                  ),
                  children: [
                    TextField(
                      controller: _customUrlsCtrl,
                      maxLines: 3,
                      decoration: const InputDecoration(
                        hintText:
                            'https://docs.langchain.com/oss/python/deepagents/rag\nhttps://docs.langchain.com/oss/python/langchain/chunking',
                      ),
                    ),
                    const SizedBox(height: 8),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Row(
                          children: [
                            Checkbox(
                              value: _crawlLinks,
                              onChanged: (v) => setState(() => _crawlLinks = v ?? false),
                            ),
                            const Text(
                              'Also crawl RAG links found on page',
                              style: TextStyle(fontSize: 12.5, color: Color(0xFF94A3B8)),
                            ),
                          ],
                        ),
                        OutlinedButton(
                          onPressed: _isScraping
                              ? null
                              : () {
                                  final urls = _customUrlsCtrl.text
                                      .split('\n')
                                      .map((e) => e.trim())
                                      .where((e) => e.isNotEmpty)
                                      .toList();
                                  if (urls.isNotEmpty) _triggerScrape(urls: urls);
                                },
                          child: const Text('Scrape Listed URLs'),
                        ),
                      ],
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 14),
          const Text(
            'Vector Search Inspector',
            style: TextStyle(fontSize: 15, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _vectorQueryCtrl,
                  onSubmitted: (_) => _runVectorSearch(),
                  decoration: const InputDecoration(
                    hintText: "Test raw semantic search in ChromaDB (e.g. 'semantic chunking' or 'MMR')",
                  ),
                ),
              ),
              const SizedBox(width: 8),
              OutlinedButton(
                onPressed: _isSearchingVectors ? null : _runVectorSearch,
                child: Text(_isSearchingVectors ? 'Searching...' : 'Search Vectors'),
              ),
            ],
          ),
          if (_vectorSearchResults.isNotEmpty) ...[
            const SizedBox(height: 10),
            SourcesGrid(sources: _vectorSearchResults, initiallyExpanded: true),
          ],
          const SizedBox(height: 16),
          Text(
            'Scraped LangChain Pages (${_pages.length})',
            style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 10),
          Wrap(
            spacing: 10,
            runSpacing: 10,
            children: _pages.map((p) {
              return Container(
                width: 280,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: const Color(0x8C1E293B),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: const Color(0x2894A3B8)),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    InkWell(
                      onTap: () => WebBridge.openUrl(p.htmlUrl),
                      child: Text(
                        p.title,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                          color: Color(0xFF7DD3FC),
                        ),
                      ),
                    ),
                    const SizedBox(height: 6),
                    Wrap(
                      spacing: 6,
                      runSpacing: 4,
                      children: [
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                          decoration: BoxDecoration(
                            color: const Color(0x29A855F7),
                            borderRadius: BorderRadius.circular(6),
                          ),
                          child: Text(
                            p.topic,
                            style: const TextStyle(fontSize: 11, color: Color(0xFFE9D5FF)),
                          ),
                        ),
                        Text(
                          '${p.chunkCount} chunks · ${p.scrapeMethod}',
                          style: const TextStyle(fontSize: 11, color: Color(0xFF94A3B8)),
                        ),
                      ],
                    ),
                    const SizedBox(height: 6),
                    Text(
                      p.summary,
                      maxLines: 3,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(fontSize: 11.5, color: Color(0xFF94A3B8), height: 1.38),
                    ),
                  ],
                ),
              );
            }).toList(),
          ),
        ],
      ),
    );
  }
}
