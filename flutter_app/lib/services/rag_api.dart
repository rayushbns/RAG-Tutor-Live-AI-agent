import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

class SourceChunk {
  final int rank;
  final String text;
  final String title;
  final String section;
  final String htmlUrl;
  final String topic;
  final double similarity;

  const SourceChunk({
    required this.rank,
    required this.text,
    required this.title,
    required this.section,
    required this.htmlUrl,
    required this.topic,
    required this.similarity,
  });

  factory SourceChunk.fromJson(Map<String, dynamic> j) => SourceChunk(
        rank: (j['rank'] ?? 1) as int,
        text: (j['text'] ?? '').toString(),
        title: (j['title'] ?? 'LangChain Docs').toString(),
        section: (j['section'] ?? 'Overview').toString(),
        htmlUrl: (j['html_url'] ?? 'https://docs.langchain.com').toString(),
        topic: (j['topic'] ?? 'rag_core').toString(),
        similarity: ((j['similarity'] ?? 0) as num).toDouble(),
      );
}

class CurriculumLesson {
  final String id;
  final int step;
  final String title;
  final String subtitle;
  final String duration;
  final List<String> keyTakeaways;

  const CurriculumLesson({
    required this.id,
    required this.step,
    required this.title,
    required this.subtitle,
    required this.duration,
    required this.keyTakeaways,
  });

  factory CurriculumLesson.fromJson(Map<String, dynamic> j) => CurriculumLesson(
        id: (j['id'] ?? '').toString(),
        step: (j['step'] ?? 1) as int,
        title: (j['title'] ?? '').toString(),
        subtitle: (j['subtitle'] ?? '').toString(),
        duration: (j['duration'] ?? '').toString(),
        keyTakeaways: ((j['key_takeaways'] ?? const []) as List<dynamic>)
            .map((e) => e.toString())
            .toList(),
      );
}

class ScrapedPageInfo {
  final String title;
  final String htmlUrl;
  final String topic;
  final int chunkCount;
  final String scrapeMethod;
  final String summary;

  const ScrapedPageInfo({
    required this.title,
    required this.htmlUrl,
    required this.topic,
    required this.chunkCount,
    required this.scrapeMethod,
    required this.summary,
  });

  factory ScrapedPageInfo.fromJson(Map<String, dynamic> j) => ScrapedPageInfo(
        title: (j['title'] ?? '').toString(),
        htmlUrl: (j['html_url'] ?? '').toString(),
        topic: (j['topic'] ?? 'rag_core').toString(),
        chunkCount: (j['chunk_count'] ?? 0) as int,
        scrapeMethod: (j['scrape_method'] ?? 'markdown').toString(),
        summary: (j['summary'] ?? '').toString(),
      );
}

class PipelineStats {
  final double retrievalMs;
  final double generationMs;
  final int chunksRetrieved;
  final int totalIndexedChunks;

  const PipelineStats({
    required this.retrievalMs,
    required this.generationMs,
    required this.chunksRetrieved,
    required this.totalIndexedChunks,
  });

  factory PipelineStats.fromJson(Map<String, dynamic> j) => PipelineStats(
        retrievalMs: ((j['retrieval_ms'] ?? 0) as num).toDouble(),
        generationMs: ((j['generation_ms'] ?? 0) as num).toDouble(),
        chunksRetrieved: (j['chunks_retrieved'] ?? 0) as int,
        totalIndexedChunks: (j['total_indexed_chunks'] ?? 0) as int,
      );
}

class RagAnswer {
  final String answerMarkdown;
  final String speechText;
  final List<SourceChunk> sources;
  final String providerUsed;
  final String? fallbackNote;
  final List<String> followups;
  final PipelineStats stats;
  final CurriculumLesson? lesson;

  const RagAnswer({
    required this.answerMarkdown,
    required this.speechText,
    required this.sources,
    required this.providerUsed,
    this.fallbackNote,
    required this.followups,
    required this.stats,
    this.lesson,
  });

  factory RagAnswer.fromJson(Map<String, dynamic> j) => RagAnswer(
        answerMarkdown: (j['answer_markdown'] ?? '').toString(),
        speechText: (j['speech_text'] ?? '').toString(),
        sources: ((j['sources'] ?? const []) as List<dynamic>)
            .map((e) => SourceChunk.fromJson(e as Map<String, dynamic>))
            .toList(),
        providerUsed: (j['provider_used'] ?? 'local_tutor').toString(),
        fallbackNote: j['fallback_note']?.toString(),
        followups: ((j['followups'] ?? const []) as List<dynamic>)
            .map((e) => e.toString())
            .toList(),
        stats: PipelineStats.fromJson(
          (j['pipeline_stats'] ?? const {}) as Map<String, dynamic>,
        ),
        lesson: j['lesson'] != null
            ? CurriculumLesson.fromJson(j['lesson'] as Map<String, dynamic>)
            : null,
      );
}

class QuizItem {
  final String id;
  final int index;
  final int total;
  final String question;
  final List<String> options;
  final String speechText;

  const QuizItem({
    required this.id,
    required this.index,
    required this.total,
    required this.question,
    required this.options,
    required this.speechText,
  });

  factory QuizItem.fromJson(Map<String, dynamic> j) => QuizItem(
        id: (j['id'] ?? 'q1').toString(),
        index: (j['index'] ?? 0) as int,
        total: (j['total'] ?? 4) as int,
        question: (j['question'] ?? '').toString(),
        options: ((j['options'] ?? const []) as List<dynamic>)
            .map((e) => e.toString())
            .toList(),
        speechText: (j['speech_text'] ?? '').toString(),
      );
}

class QuizGradeResult {
  final bool correct;
  final int correctIndex;
  final String explanationMarkdown;
  final String speechText;
  final List<SourceChunk> sources;

  const QuizGradeResult({
    required this.correct,
    required this.correctIndex,
    required this.explanationMarkdown,
    required this.speechText,
    required this.sources,
  });

  factory QuizGradeResult.fromJson(Map<String, dynamic> j) => QuizGradeResult(
        correct: (j['correct'] ?? false) as bool,
        correctIndex: (j['correct_index'] ?? 0) as int,
        explanationMarkdown: (j['explanation_markdown'] ?? '').toString(),
        speechText: (j['speech_text'] ?? '').toString(),
        sources: ((j['sources'] ?? const []) as List<dynamic>)
            .map((e) => SourceChunk.fromJson(e as Map<String, dynamic>))
            .toList(),
      );
}

class SystemStatus {
  final int totalPages;
  final int totalChunks;
  final List<ScrapedPageInfo> pages;
  final List<CurriculumLesson> curriculum;
  final bool geminiEnv;
  final bool openaiEnv;

  const SystemStatus({
    required this.totalPages,
    required this.totalChunks,
    required this.pages,
    required this.curriculum,
    required this.geminiEnv,
    required this.openaiEnv,
  });

  factory SystemStatus.fromJson(Map<String, dynamic> j) {
    final env = (j['env_providers'] ?? const {}) as Map<String, dynamic>;
    return SystemStatus(
      totalPages: (j['total_pages'] ?? 0) as int,
      totalChunks: (j['total_chunks'] ?? 0) as int,
      pages: ((j['pages'] ?? const []) as List<dynamic>)
          .map((e) => ScrapedPageInfo.fromJson(e as Map<String, dynamic>))
          .toList(),
      curriculum: ((j['curriculum'] ?? const []) as List<dynamic>)
          .map((e) => CurriculumLesson.fromJson(e as Map<String, dynamic>))
          .toList(),
      geminiEnv: (env['gemini_configured'] ?? false) as bool,
      openaiEnv: (env['openai_configured'] ?? false) as bool,
    );
  }
}

class LiveKitStatus {
  final bool configured;
  final String livekitUrl;
  final String avatarProvider;
  final String tavusVoiceSource;
  final String geminiVoice;
  final String openaiVoice;
  final String tavusReplicaId;
  final String tavusPersonaId;
  final String simliFaceId;
  final String beyAvatarId;
  final Map<String, bool> savedFields;
  final bool agentRunning;
  final String? agentError;
  final List<String> missing;

  const LiveKitStatus({
    required this.configured,
    required this.livekitUrl,
    required this.avatarProvider,
    this.tavusVoiceSource = 'realtime',
    this.geminiVoice = 'Charon',
    this.openaiVoice = 'ash',
    this.tavusReplicaId = '',
    this.tavusPersonaId = '',
    this.simliFaceId = '',
    this.beyAvatarId = '',
    this.savedFields = const {},
    required this.agentRunning,
    this.agentError,
    required this.missing,
  });

  factory LiveKitStatus.fromJson(Map<String, dynamic> j) {
    final rawSaved = (j['saved_fields'] ?? const {}) as Map<String, dynamic>;
    return LiveKitStatus(
      configured: (j['configured'] ?? false) as bool,
      livekitUrl: (j['livekit_url'] ?? '').toString(),
      avatarProvider: (j['avatar_provider'] ?? 'tavus').toString(),
      tavusVoiceSource: (j['tavus_voice_source'] ?? 'realtime').toString(),
      geminiVoice: (j['gemini_voice'] ?? 'Charon').toString(),
      openaiVoice: (j['openai_voice'] ?? 'ash').toString(),
      tavusReplicaId: (j['tavus_replica_id'] ?? '').toString(),
      tavusPersonaId: (j['tavus_persona_id'] ?? '').toString(),
      simliFaceId: (j['simli_face_id'] ?? '').toString(),
      beyAvatarId: (j['bey_avatar_id'] ?? '').toString(),
      savedFields: rawSaved.map((k, v) => MapEntry(k, v == true)),
      agentRunning: (j['agent_running'] ?? false) as bool,
      agentError: j['agent_error']?.toString(),
      missing: ((j['missing'] ?? const []) as List<dynamic>)
          .map((e) => e.toString())
          .toList(),
    );
  }
}

class LiveKitTokenInfo {
  final String token;
  final String url;
  final String room;
  final String avatarProvider;
  final String tavusVoiceSource;
  final String? conversationId;

  const LiveKitTokenInfo({
    required this.token,
    required this.url,
    required this.room,
    required this.avatarProvider,
    this.tavusVoiceSource = 'realtime',
    this.conversationId,
  });

  factory LiveKitTokenInfo.fromJson(Map<String, dynamic> j) => LiveKitTokenInfo(
        token: (j['token'] ?? '').toString(),
        url: (j['url'] ?? '').toString(),
        room: (j['room'] ?? '').toString(),
        avatarProvider: (j['avatar_provider'] ?? 'tavus').toString(),
        tavusVoiceSource: (j['tavus_voice_source'] ?? 'realtime').toString(),
        conversationId: j['conversation_id']?.toString(),
      );
}

class RagApiClient {
  String get _baseUrl {
    if (kIsWeb) {
      // In release builds served by FastAPI, use same-origin relative URLs on any port.
      if (!kDebugMode) return '';
      final host = Uri.base.host;
      final port = Uri.base.port;
      if (port == 5000) return '';
      return 'http://${host.isEmpty ? '127.0.0.1' : host}:5000';
    }
    return 'http://127.0.0.1:5000';
  }

  Uri _uri(String path) => Uri.parse('$_baseUrl$path');

  Future<SystemStatus> fetchStatus() async {
    final res = await http.get(_uri('/api/status'));
    if (res.statusCode != 200) throw Exception('Status error (${res.statusCode})');
    return SystemStatus.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<RagAnswer> ask({
    required String question,
    required List<Map<String, String>> history,
    required Map<String, dynamic> settings,
  }) async {
    final res = await http.post(
      _uri('/api/ask'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'question': question,
        'history': history,
        'settings': settings,
        'top_k': 5,
      }),
    );
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    if (res.statusCode != 200) {
      throw Exception(data['error'] ?? 'Request failed');
    }
    return RagAnswer.fromJson(data);
  }

  Future<RagAnswer> startLesson({
    required String lessonId,
    required Map<String, dynamic> settings,
  }) async {
    final res = await http.post(
      _uri('/api/lesson/${Uri.encodeComponent(lessonId)}'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'settings': settings}),
    );
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    if (res.statusCode != 200) {
      throw Exception(data['error'] ?? 'Lesson load failed');
    }
    return RagAnswer.fromJson(data);
  }

  Future<QuizItem> fetchQuiz(int index) async {
    final res = await http.get(_uri('/api/quiz?index=$index'));
    if (res.statusCode != 200) throw Exception('Quiz load failed');
    return QuizItem.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<QuizGradeResult> gradeQuiz({
    required String quizId,
    required int selectedIndex,
    required Map<String, dynamic> settings,
  }) async {
    final res = await http.post(
      _uri('/api/quiz/grade'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'quiz_id': quizId,
        'selected_index': selectedIndex,
        'settings': settings,
      }),
    );
    if (res.statusCode != 200) throw Exception('Grading failed');
    return QuizGradeResult.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<List<SourceChunk>> searchChunks(String query) async {
    final res = await http.post(
      _uri('/api/search_chunks'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'query': query, 'top_k': 6}),
    );
    if (res.statusCode != 200) throw Exception('Vector search failed');
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    return ((data['chunks'] ?? const []) as List<dynamic>)
        .map((e) => SourceChunk.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<void> triggerScrape({
    List<String>? urls,
    bool reset = false,
    bool crawlLinks = false,
  }) async {
    final res = await http.post(
      _uri('/api/scrape'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'urls': urls,
        'reset': reset,
        'crawl_links': crawlLinks,
        'max_pages': 20,
      }),
    );
    if (res.statusCode != 200 && res.statusCode != 409) {
      throw Exception('Failed to start scrape');
    }
  }

  Future<Map<String, dynamic>> fetchScrapeStatus() async {
    final res = await http.get(_uri('/api/scrape/status'));
    if (res.statusCode != 200) throw Exception('Status check failed');
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  Future<LiveKitStatus> fetchLiveKitStatus() async {
    final res = await http.get(_uri('/api/livekit/status'));
    if (res.statusCode != 200) throw Exception('LiveKit status failed');
    return LiveKitStatus.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<LiveKitStatus> saveLiveKitConfig(Map<String, String> config) async {
    final res = await http.post(
      _uri('/api/livekit/config'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(config),
    );
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    if (res.statusCode != 200) {
      throw Exception(data['error'] ?? 'Failed to save LiveKit config');
    }
    return LiveKitStatus.fromJson(data['status'] as Map<String, dynamic>);
  }

  Future<LiveKitTokenInfo> fetchLiveKitToken({String? room}) async {
    final res = await http.post(
      _uri('/api/livekit/token'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        if (room != null && room.isNotEmpty) 'room': room,
        'auto_start_agent': true,
      }),
    );
    final data = jsonDecode(res.body) as Map<String, dynamic>;
    if (res.statusCode != 200) {
      throw Exception(data['error'] ?? 'Failed to create LiveKit token');
    }
    return LiveKitTokenInfo.fromJson(data);
  }

  Future<void> stopLiveKitAgent() async {
    await http.post(_uri('/api/livekit/agent/stop'));
  }

  Future<void> endTavusConversation({String? room, String? conversationId}) async {
    await http.post(
      _uri('/api/livekit/tavus/end'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        if (room != null) 'room': room,
        if (conversationId != null) 'conversation_id': conversationId,
      }),
    );
  }
}
