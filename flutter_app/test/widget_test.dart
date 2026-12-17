import 'package:flutter_test/flutter_test.dart';
import 'package:rag_teacher_ui/main.dart';

void main() {
  testWidgets('RagTeacherApp renders Dev and workspace tabs', (WidgetTester tester) async {
    await tester.pumpWidget(const RagTeacherApp());
    await tester.pump();

    expect(find.text('LangChain RAG Teacher'), findsOneWidget);
    expect(find.text('Dev'), findsOneWidget);
    expect(find.text('Ask Dev (Chat & Voice)'), findsOneWidget);
    expect(find.text('RAG Course (6 Lessons)'), findsOneWidget);
  });
}
