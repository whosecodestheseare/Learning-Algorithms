#  Bayes theorem is a way of calculating the chances that a given parameter is true if the situation is such that you
#  can never be a hundred percent certain. Like throwing a red ball behind you and then following it with many blue balls
# and only being able to guess where the red ball is from data about the blue balls given back to you by a friend.
# It is a very simple concept and algorithm but it manages to mirror how the brain works with surprising accuracy. 
# The abalogy being that the brain is in Plato's cave and yuor arms, legs and senses then act as your friend feeding
# you information that by its nature cannot be 100% accurate.
#
# This concept can be visualised through probability trees and object oriented programming styles. 
# Famous uses of bayes theorem include SPAM filters, fraud detectors, figuring out the probability of disease given a positive test.
# I plan to study these decision making systems and then build my own 
# eg. to figure out the probability that a particular poem belongs to its author.
# AI is notoriously bad at programming. I'd like to code one that writes in the style of my favourite Gutenberg authors. 
# 
#

import math  # Provides logarithm and exponential functions for probability calculations.
import re  # Provides regular expressions for splitting text into tokens.
from collections import Counter, defaultdict  # Provides counting dictionaries for model statistics.


class NaiveBayesTextClassifier:  # Defines the text-classification model.
	"""A multinomial Naive Bayes classifier for text documents."""  # Documents the class purpose.

	def __init__(self, alpha=1.0):  # Initializes a classifier with a smoothing parameter.
		if alpha <= 0:  # Checks that smoothing is mathematically valid.
			raise ValueError("alpha must be greater than zero")  # Rejects invalid smoothing values.
		self.alpha = alpha  # Stores the Laplace-smoothing value.
		self.classes_ = []  # Stores the labels discovered during training.
		self.vocabulary_ = set()  # Stores every unique token in the training data.
		self.class_counts_ = Counter()  # Counts documents belonging to each class.
		self.word_counts_ = defaultdict(Counter)  # Counts each word separately for each class.
		self.total_words_ = Counter()  # Counts all tokens belonging to each class.
		self.total_documents_ = 0  # Stores the number of training documents.

	@staticmethod  # Marks tokenization as independent of classifier state.
	def _tokenize(text):  # Converts one document into normalized word tokens.
		return re.findall(r"[a-z0-9]+", text.lower())  # Finds lowercase alphanumeric token sequences.

	def fit(self, texts, labels):  # Learns word and class statistics from labeled documents.
		texts, labels = list(texts), list(labels)  # Materializes the inputs for repeated access and length checks.
		if not texts or len(texts) != len(labels):  # Validates that every document has a corresponding label.
			raise ValueError("texts and labels must be non-empty and have equal lengths")  # Reports invalid training data.

		self.classes_ = sorted(set(labels), key=str)  # Collects unique labels in a deterministic order.
		self.vocabulary_.clear()  # Removes vocabulary from any previous training run.
		self.class_counts_.clear()  # Removes previous document-class counts.
		self.word_counts_.clear()  # Removes previous per-class word counts.
		self.total_words_.clear()  # Removes previous per-class token totals.
		self.total_documents_ = len(texts)  # Records the number of current training documents.

		for text, label in zip(texts, labels):  # Processes each document together with its label.
			tokens = self._tokenize(text)  # Normalizes the document into tokens.
			self.class_counts_[label] += 1  # Increments the document count for this class.
			self.word_counts_[label].update(tokens)  # Adds this document's word counts to its class.
			self.total_words_[label] += len(tokens)  # Adds this document's token count to its class total.
			self.vocabulary_.update(tokens)  # Adds newly observed tokens to the vocabulary.
		return self  # Returns the trained classifier for convenient chaining.

	def _log_probabilities(self, text):  # Calculates a log score for each class and one document.
		vocabulary_size = len(self.vocabulary_)  # Gets the number of known unique tokens.
		if not vocabulary_size:  # Checks whether training produced any vocabulary.
			raise ValueError("training data contains no words")  # Prevents probability calculations with no words.
		result = {}  # Creates a mapping from class labels to log scores.
		for label in self.classes_:  # Scores the document against every known class.
			log_probability = math.log(self.class_counts_[label] / self.total_documents_)  # Starts with the class prior.
			denominator = self.total_words_[label] + self.alpha * vocabulary_size  # Builds the smoothed class denominator.
			for token in self._tokenize(text):  # Examines each token in the input document.
				if token in self.vocabulary_:  # Ignores words not seen during training.
					numerator = self.word_counts_[label][token] + self.alpha  # Applies smoothing to the token count.
					log_probability += math.log(numerator / denominator)  # Adds the token's log likelihood.
			result[label] = log_probability  # Saves the completed score for this class.
		return result  # Returns all class log scores.

	def predict(self, texts):  # Selects the most likely class for each document.
		if not self.classes_:  # Checks that training has happened before prediction.
			raise ValueError("fit the classifier before prediction")  # Reports an untrained classifier.
		return [max(self._log_probabilities(text), key=self._log_probabilities(text).get)  # Chooses the highest-scoring label.
				for text in texts]  # Repeats classification for every input document.

	def predict_one(self, text):  # Classifies a single document.
		return self.predict([text])[0]  # Reuses batch prediction and extracts its only result.

	def predict_proba(self, texts):  # Converts class scores into normalized probabilities.
		probabilities = []  # Creates the output list for all documents.
		for text in texts:  # Processes each input document.
			scores = self._log_probabilities(text)  # Calculates one log score per class.
			maximum = max(scores.values())  # Finds the largest score for numerical stability.
			exponentials = {label: math.exp(score - maximum) for label, score in scores.items()}  # Converts shifted scores to positive values.
			total = sum(exponentials.values())  # Calculates the normalization constant.
			probabilities.append({label: value / total for label, value in exponentials.items()})  # Stores probabilities that sum to one.
		return probabilities  # Returns probability mappings for all documents.


if __name__ == "__main__":  # Runs the example only when this file is executed directly.
	training_texts = [  # Defines example documents used to train the classifier.
		"Win money now claim your free prize",  # Provides a spam training example.
		"Exclusive offer click to win cash",  # Provides another spam training example.
		"Meeting scheduled for tomorrow morning",  # Provides a ham training example.
		"Please review the project report",  # Provides another ham training example.
	]  # Ends the training-document list.
	training_labels = ["spam", "spam", "ham", "ham"]  # Assigns one label to each training document.

	classifier = NaiveBayesTextClassifier(alpha=1.0)  # Creates the classifier with standard smoothing.
	classifier.fit(training_texts, training_labels)  # Trains the classifier on the example data.

	test_texts = ["free cash offer", "please review the meeting report"]  # Defines documents to classify.
	for text, label, probabilities in zip(  # Iterates over each test document and its predictions.
		test_texts, classifier.predict(test_texts), classifier.predict_proba(test_texts)  # Supplies texts, labels, and probabilities.
	):  # Completes the multi-line zip call.
		print(f"{text!r} -> {label} ({probabilities})")  # Displays each document's prediction and probabilities.
