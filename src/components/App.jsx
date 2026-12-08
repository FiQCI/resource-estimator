import React, { useState } from 'react';
import ResourceEstimator from './ResourceEstimator';
import Documentation, { DocumentationButton } from './Documentation';

function App({ documentationHtml }) {
	// State to control documentation visibility
	const [isDocumentationOpen, setIsDocumentationOpen] = useState(false);

	// Function to open documentation
	const openDocumentation = () => {
		setIsDocumentationOpen(true);
	};

	// Function to close documentation
	const closeDocumentation = () => {
		setIsDocumentationOpen(false);
	};

	return (
		<div className="@container text-base leading-normal text-on-surface">
			<div className="mb-4 flex justify-end">
				<DocumentationButton onClick={openDocumentation} />
			</div>

			<ResourceEstimator />

			{/* Documentation component */}
			<Documentation
				isOpen={isDocumentationOpen}
				onClose={closeDocumentation}
				html={documentationHtml}
			/>
		</div>
	);
}

export default App;
